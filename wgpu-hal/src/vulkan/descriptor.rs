use alloc::vec::Vec;
use arrayvec::ArrayVec;
use ash::vk;
use hashbrown::{HashMap, HashSet};

const POOL_MIN_SETS: u32 = 64;
/// Every descriptor an update-after-bind pool can hold counts against
/// `maxUpdateAfterBindDescriptorsInAllPools` (1048576 on Intel's Windows driver) as soon as
/// the pool exists, and one set of a binding array layout may hold tens of thousands, so these
/// pools start from a single set and grow by doubling.
const UPDATE_AFTER_BIND_POOL_MIN_SETS: u32 = 1;
const POOL_MAX_SETS: u32 = 512;

/// The dynamic counts are tracked separately since dynamic textures/buffers
/// have distinct descriptor types compared to their non-dynamic counterparts.
#[derive(Debug, Default, Clone, PartialEq, Eq, Hash)]
pub struct DescriptorCounts {
    pub sampler: u32,
    pub sampled_image: u32,
    pub storage_image: u32,
    pub uniform_buffer: u32,
    pub uniform_buffer_dynamic: u32,
    pub storage_buffer: u32,
    pub storage_buffer_dynamic: u32,
    pub acceleration_structure: u32,
}

impl DescriptorCounts {
    fn total(&self) -> u32 {
        self.sampler
            + self.sampled_image
            + self.storage_image
            + self.uniform_buffer
            + self.uniform_buffer_dynamic
            + self.storage_buffer
            + self.storage_buffer_dynamic
            + self.acceleration_structure
    }
}

#[derive(Debug)]
pub struct DescriptorSet {
    raw: vk::DescriptorSet,
    bucket_key: BucketKey,
    pool_index: usize,
}

impl DescriptorSet {
    pub fn raw(&self) -> vk::DescriptorSet {
        self.raw
    }
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct BucketKey {
    counts: DescriptorCounts,
    update_after_bind: bool,
}

impl BucketKey {
    fn min_pool_sets(&self) -> u32 {
        if self.update_after_bind {
            UPDATE_AFTER_BIND_POOL_MIN_SETS
        } else {
            POOL_MIN_SETS
        }
    }

    fn update_after_bind_descriptors(&self, sets: u32) -> u32 {
        if self.update_after_bind {
            self.counts.total() * sets
        } else {
            0
        }
    }
}

/// Descriptors held by all update-after-bind pools, which together may not exceed
/// `maxUpdateAfterBindDescriptorsInAllPools`.
struct UpdateAfterBindPoolBudget {
    max_descriptors_in_all_pools: u32,
    descriptors_in_all_pools: u32,
}

impl UpdateAfterBindPoolBudget {
    fn sets_that_fit(&self, key: &BucketKey) -> u32 {
        if !key.update_after_bind {
            return u32::MAX;
        }
        let remaining = self.max_descriptors_in_all_pools - self.descriptors_in_all_pools;
        remaining / key.counts.total().max(1)
    }

    fn destroy_pool(&mut self, device: &ash::Device, key: &BucketKey, pool: Pool) {
        unsafe { device.destroy_descriptor_pool(pool.raw, None) };
        self.descriptors_in_all_pools -= key.update_after_bind_descriptors(pool.capacity);
    }
}

struct Pool {
    raw: vk::DescriptorPool,
    capacity: u32,
    available: u32,
    /// Set when the driver refused to allocate from this pool despite it
    /// having free capacity, making `alloc` skip it until the pool is empty
    /// again and can be reset.
    fragmented: bool,
}

/// Keeps track of all pools created with this bucket's [`BucketKey`].
#[derive(Default)]
struct Bucket {
    /// We keep track of all descriptor set layouts that might use this bucket.
    /// If the set becomes empty, the bucket is destroyed.
    layouts: HashSet<vk::DescriptorSetLayout>,
    pools: Vec<Pool>,
    available_sets: u32,
    allocated_sets: u32,
}

impl Bucket {
    fn create_pool(
        &mut self,
        device: &ash::Device,
        key: &BucketKey,
        capacity_hint: u32,
        budget: &mut UpdateAfterBindPoolBudget,
    ) -> Result<(usize, &mut Pool), crate::DeviceError> {
        let max_sets = budget.sets_that_fit(key);
        if max_sets == 0 {
            return Err(crate::DeviceError::OutOfMemory);
        }
        let index = self.pools.len();
        let pool = create_descriptor_pool(device, key, capacity_hint, max_sets)?;
        budget.descriptors_in_all_pools += key.update_after_bind_descriptors(pool.capacity);
        self.available_sets += pool.capacity;
        self.pools.push(pool);
        Ok((index, self.pools.last_mut().unwrap()))
    }
}

pub struct DescriptorAllocator {
    buckets: HashMap<BucketKey, Bucket>,
    update_after_bind_pool_budget: UpdateAfterBindPoolBudget,
}

impl super::BindGroupLayout {
    fn bucket_key(&self) -> BucketKey {
        let update_after_bind = self.contains_binding_arrays;
        let counts = self.desc_count.clone();
        BucketKey {
            counts,
            update_after_bind,
        }
    }
}

impl DescriptorAllocator {
    pub fn new(max_update_after_bind_descriptors_in_all_pools: u32) -> Self {
        DescriptorAllocator {
            buckets: HashMap::default(),
            update_after_bind_pool_budget: UpdateAfterBindPoolBudget {
                max_descriptors_in_all_pools: max_update_after_bind_descriptors_in_all_pools,
                descriptors_in_all_pools: 0,
            },
        }
    }

    pub fn register_layout(
        &mut self,
        device: &ash::Device,
        layout: &super::BindGroupLayout,
    ) -> Result<(), crate::DeviceError> {
        let key = layout.bucket_key();
        let bucket = match self.buckets.entry(key) {
            hashbrown::hash_map::Entry::Occupied(occupied_entry) => occupied_entry.into_mut(),
            hashbrown::hash_map::Entry::Vacant(vacant_entry) => {
                let mut bucket = Bucket::default();
                // Create at least 1 pool upfront instead of doing this when
                // creating the first bind group.
                let key = vacant_entry.key();
                bucket.create_pool(
                    device,
                    key,
                    key.min_pool_sets(),
                    &mut self.update_after_bind_pool_budget,
                )?;
                vacant_entry.insert(bucket)
            }
        };

        assert!(bucket.layouts.insert(layout.raw));

        Ok(())
    }

    pub fn unregister_layout(&mut self, device: &ash::Device, layout: &super::BindGroupLayout) {
        let key = layout.bucket_key();
        let bucket = self.buckets.get_mut(&key).unwrap();

        assert!(bucket.layouts.remove(&layout.raw));

        if bucket.layouts.is_empty() {
            // Remove the bucket and destroy any remaining pools.
            let bucket = self.buckets.remove(&key).unwrap();
            for pool in bucket.pools {
                assert_eq!(
                    pool.available, pool.capacity,
                    "pool is not empty, at least one DescriptorSet has not been freed"
                );
                self.update_after_bind_pool_budget
                    .destroy_pool(device, &key, pool);
            }
        }
    }

    pub unsafe fn alloc(
        &mut self,
        device: &ash::Device,
        layout: &super::BindGroupLayout,
    ) -> Result<DescriptorSet, crate::DeviceError> {
        let key = layout.bucket_key();
        let bucket = self.buckets.get_mut(&key).unwrap();
        let capacity_hint = bucket.allocated_sets;

        // Prefer smaller/older/fuller pools for new allocations to prevent
        // fragmentation and possibly fragmentation of hardware resources
        // (VK_ERROR_FRAGMENTATION)
        let mut candidate = bucket
            .pools
            .iter()
            .position(|pool| !pool.fragmented && pool.available != 0);

        let (raw, pool_index) = loop {
            let index = match candidate {
                Some(index) => index,
                None => {
                    bucket
                        .create_pool(
                            device,
                            &key,
                            capacity_hint,
                            &mut self.update_after_bind_pool_budget,
                        )?
                        .0
                }
            };
            let created_pool = candidate.is_none();

            let vk_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(bucket.pools[index].raw)
                .set_layouts(core::slice::from_ref(&layout.raw));

            // From https://docs.vulkan.org/refpages/latest/refpages/source/VkDescriptorPoolCreateInfo.html#_description
            // > if all sets allocated from the pool since it was created or
            // > most recently reset use the same number of descriptors
            // > (of each type) and the requested allocation also uses that
            // > same number of descriptors (of each type), then
            // > fragmentation must not cause an allocation failure
            //
            // These pools satisfy that condition, but some drivers (e.g.
            // Mali) fail such allocations anyway once a pool has served
            // a number of allocations; freeing sets does not make the
            // pool usable again, only resetting it does.
            //
            // Recover instead of failing: reset a pool that has no live sets,
            // otherwise mark the pool `fragmented` so that allocations skip
            // it. A fragmented pool is reset once its last set is freed.
            //
            // See https://github.com/gfx-rs/wgpu/pull/10264
            match unsafe { device.allocate_descriptor_sets(&vk_info) } {
                Ok(sets) => break (sets[0], index),
                Err(vk::Result::ERROR_FRAGMENTED_POOL | vk::Result::ERROR_OUT_OF_POOL_MEMORY) => {
                    if created_pool {
                        // A fresh pool failing to allocate even a single set leaves
                        // no pool left to fall back to, so drop it and give up.
                        let pool = bucket.pools.pop().unwrap();
                        bucket.available_sets -= pool.capacity;
                        self.update_after_bind_pool_budget
                            .destroy_pool(device, &key, pool);
                        log::error!(
                            "descriptor set allocation from a fresh pool failed unexpectedly"
                        );
                        return Err(crate::DeviceError::OutOfMemory);
                    }

                    // Resetting a pool restores the spec guarantee that
                    // fragmentation cannot cause an allocation failure, but it
                    // implicitly frees all of the pool's sets, so only reset a
                    // pool that has no live sets.
                    let pool = &bucket.pools[index];
                    if pool.available == pool.capacity {
                        let reset_result = unsafe {
                            device.reset_descriptor_pool(
                                pool.raw,
                                vk::DescriptorPoolResetFlags::empty(),
                            )
                        };
                        if reset_result.is_ok() {
                            match unsafe { device.allocate_descriptor_sets(&vk_info) } {
                                Ok(sets) => break (sets[0], index),
                                Err(
                                    vk::Result::ERROR_FRAGMENTED_POOL
                                    | vk::Result::ERROR_OUT_OF_POOL_MEMORY,
                                ) => {}
                                Err(err) => return Err(super::map_host_device_oom_err(err)),
                            }
                        }
                    }

                    let available = bucket.pools[index].available;
                    let capacity = bucket.pools[index].capacity;
                    bucket.pools[index].fragmented = true;
                    bucket.available_sets -= available;
                    log::debug!(
                        "Retiring fragmented descriptor pool ({available}/{capacity} sets free), retrying on another pool"
                    );
                    candidate = bucket
                        .pools
                        .iter()
                        .position(|pool| !pool.fragmented && pool.available != 0);
                }
                Err(err) => return Err(super::map_host_device_oom_err(err)),
            }
        };

        let pool = &mut bucket.pools[pool_index];
        pool.available -= 1;
        bucket.available_sets -= 1;
        bucket.allocated_sets += 1;

        Ok(DescriptorSet {
            raw,
            bucket_key: key,
            pool_index,
        })
    }

    pub unsafe fn free(&mut self, device: &ash::Device, set: DescriptorSet) {
        let bucket = self.buckets.get_mut(&set.bucket_key).unwrap();
        let pool = bucket.pools.get_mut(set.pool_index).unwrap();

        let result =
            unsafe { device.free_descriptor_sets(pool.raw, core::slice::from_ref(&set.raw())) };
        if let Err(err) = result {
            // vkFreeDescriptorSets is documented to return:
            // - VK_ERROR_UNKNOWN
            // - VK_ERROR_VALIDATION_FAILED (we shouldn't encounter this one)
            // wgpu-hal doesn't currently report errors in destroy functions.
            // Panic here for now. It might be ok to ignore the error but the
            // proper solution would probably be to lose the device.
            panic!("vkFreeDescriptorSets error: {err}, please report this error");
        }

        pool.available += 1;

        if !pool.fragmented {
            bucket.available_sets += 1;
        } else if pool.available == pool.capacity {
            // A fragmented pool's free sets are unusable until it is reset, so
            // they do not count towards `available_sets`.
            // On Mali, freeing sets does not make such a pool usable again;
            // resetting it is what does, and that is only safe once no sets are live.
            let reset_result = unsafe {
                device.reset_descriptor_pool(pool.raw, vk::DescriptorPoolResetFlags::empty())
            };
            if reset_result.is_ok() {
                pool.fragmented = false;
                bucket.available_sets += pool.capacity;
            }
        }
        bucket.allocated_sets -= 1;

        // Do not immediately destroy empty pools since they might have
        // been recently created.
        // Destroy a pool only if it's empty and we have 1/4th its capacity
        // in other pools.
        // Note that this logic will never destroy the last pool.
        let last = bucket.pools.last().unwrap();
        let last_available = last.available;
        let last_capacity = last.capacity;
        // Only a non-fragmented pool contributes its capacity to
        // `available_sets`.
        let last_contribution = if last.fragmented { 0 } else { last_capacity };
        if last_available == last_capacity
            && bucket.available_sets - last_contribution > last_capacity / 4
        {
            let pool = bucket.pools.pop().unwrap();
            bucket.available_sets -= last_contribution;
            self.update_after_bind_pool_budget
                .destroy_pool(device, &set.bucket_key, pool);
        }
    }
}

impl Drop for DescriptorAllocator {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            assert!(
                self.buckets.is_empty(),
                "buckets are not empty, at least one BGL has not been unregistered"
            )
        }
    }
}

fn create_descriptor_pool(
    device: &ash::Device,
    key: &BucketKey,
    capacity_hint: u32,
    max_sets: u32,
) -> Result<Pool, crate::DeviceError> {
    let counts = &key.counts;

    const NR_OF_DESCRIPTOR_TYPES: usize = 8;

    use vk::DescriptorType as Dt;
    let counts: [_; NR_OF_DESCRIPTOR_TYPES] = [
        (Dt::SAMPLER, counts.sampler),
        (Dt::SAMPLED_IMAGE, counts.sampled_image),
        (Dt::STORAGE_IMAGE, counts.storage_image),
        (Dt::UNIFORM_BUFFER, counts.uniform_buffer),
        (Dt::UNIFORM_BUFFER_DYNAMIC, counts.uniform_buffer_dynamic),
        (Dt::STORAGE_BUFFER, counts.storage_buffer),
        (Dt::STORAGE_BUFFER_DYNAMIC, counts.storage_buffer_dynamic),
        (
            Dt::ACCELERATION_STRUCTURE_KHR,
            counts.acceleration_structure,
        ),
    ];

    let capacity = pool_capacity(
        key.min_pool_sets(),
        capacity_hint,
        max_sets,
        counts.iter().map(|&(_, count)| count),
    );

    let pool_sizes = counts
        .into_iter()
        .filter(|&(_, count)| count != 0)
        .map(|(ty, count)| vk::DescriptorPoolSize {
            ty,
            descriptor_count: count * capacity,
        })
        .collect::<ArrayVec<_, NR_OF_DESCRIPTOR_TYPES>>();

    // Prior to Vulkan 1.3.215 `poolSizeCount` was required to be non-zero, so
    // add a single small sampler entry if `pool_sizes` would otherwise be
    // empty.
    let mut pool_sizes = pool_sizes;
    if pool_sizes.is_empty() {
        pool_sizes.push(vk::DescriptorPoolSize {
            ty: Dt::SAMPLER,
            descriptor_count: 1,
        });
    }

    let mut flags = vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET;
    if key.update_after_bind {
        flags |= vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND;
    };

    let vk_info = vk::DescriptorPoolCreateInfo::default()
        .flags(flags)
        .max_sets(capacity)
        .pool_sizes(&pool_sizes);

    let raw = unsafe { device.create_descriptor_pool(&vk_info, None) }
        .map_err(super::map_host_device_oom_and_fragmentation_err)?;

    Ok(Pool {
        raw,
        capacity,
        available: capacity,
        fragmented: false,
    })
}

/// Bounded doubling growth from `capacity_hint`, lowered to `max_sets` and so that no
/// `count * capacity` overflows. The result might not be a power of 2 but that's ok.
fn pool_capacity(
    min_sets: u32,
    capacity_hint: u32,
    max_sets: u32,
    descriptor_counts: impl IntoIterator<Item = u32>,
) -> u32 {
    let capacity = capacity_hint
        .clamp(min_sets, POOL_MAX_SETS)
        .next_power_of_two()
        .min(max_sets);
    descriptor_counts
        .into_iter()
        .fold(capacity, |capacity, count| {
            (u32::MAX / count.max(1)).min(capacity)
        })
}

#[cfg(test)]
mod tests {
    use alloc::{boxed::Box, vec::Vec};
    use core::{cell::RefCell, ffi::c_void, ptr};

    use ash::vk::{self, Handle as _};
    use hashbrown::{HashMap, HashSet};

    use super::{
        super::BindGroupLayout, pool_capacity, BucketKey, DescriptorAllocator, DescriptorCounts,
        UpdateAfterBindPoolBudget, POOL_MAX_SETS, POOL_MIN_SETS,
    };

    const INTEL_WINDOWS_MAX_UPDATE_AFTER_BIND_DESCRIPTORS_IN_ALL_POOLS: u32 = 1_048_576;

    fn bindless_key() -> BucketKey {
        BucketKey {
            counts: DescriptorCounts {
                sampler: 3 * 2048,
                sampled_image: 8 * 2048,
                storage_buffer: 2 * 2048,
                ..DescriptorCounts::default()
            },
            update_after_bind: true,
        }
    }

    fn reserve_pool(
        budget: &mut UpdateAfterBindPoolBudget,
        key: &BucketKey,
        capacity_hint: u32,
    ) -> Option<u32> {
        let max_sets = budget.sets_that_fit(key);
        if max_sets == 0 {
            return None;
        }
        let capacity = pool_capacity(
            key.min_pool_sets(),
            capacity_hint,
            max_sets,
            [
                key.counts.sampler,
                key.counts.sampled_image,
                key.counts.storage_buffer,
            ],
        );
        budget.descriptors_in_all_pools += key.update_after_bind_descriptors(capacity);
        Some(capacity)
    }

    #[test]
    fn update_after_bind_pools_never_hold_more_descriptors_than_the_device_allows() {
        let key = bindless_key();
        let mut budget = UpdateAfterBindPoolBudget {
            max_descriptors_in_all_pools:
                INTEL_WINDOWS_MAX_UPDATE_AFTER_BIND_DESCRIPTORS_IN_ALL_POOLS,
            descriptors_in_all_pools: 0,
        };
        let mut allocated_sets = 0;
        let mut capacities = Vec::new();
        while let Some(capacity) = reserve_pool(&mut budget, &key, allocated_sets) {
            assert!(
                budget.descriptors_in_all_pools
                    <= INTEL_WINDOWS_MAX_UPDATE_AFTER_BIND_DESCRIPTORS_IN_ALL_POOLS
            );
            allocated_sets += capacity;
            capacities.push(capacity);
        }
        let sets_that_fit =
            INTEL_WINDOWS_MAX_UPDATE_AFTER_BIND_DESCRIPTORS_IN_ALL_POOLS / key.counts.total();
        assert_eq!(allocated_sets, sets_that_fit);
        assert_eq!(&capacities[..3], &[1, 1, 2]);
    }

    #[test]
    fn update_after_bind_pools_fit_what_other_pools_left_of_the_budget() {
        let key = bindless_key();
        let budget = UpdateAfterBindPoolBudget {
            max_descriptors_in_all_pools:
                INTEL_WINDOWS_MAX_UPDATE_AFTER_BIND_DESCRIPTORS_IN_ALL_POOLS,
            descriptors_in_all_pools: key.update_after_bind_descriptors(4),
        };
        let remaining = INTEL_WINDOWS_MAX_UPDATE_AFTER_BIND_DESCRIPTORS_IN_ALL_POOLS
            - key.update_after_bind_descriptors(4);
        assert_eq!(budget.sets_that_fit(&key), remaining / key.counts.total());
    }

    #[test]
    fn pools_without_binding_arrays_keep_their_size_and_ignore_the_budget() {
        let key = BucketKey {
            counts: DescriptorCounts {
                uniform_buffer: 2,
                sampled_image: 4,
                ..DescriptorCounts::default()
            },
            update_after_bind: false,
        };
        let budget = UpdateAfterBindPoolBudget {
            max_descriptors_in_all_pools: 0,
            descriptors_in_all_pools: 0,
        };
        let max_sets = budget.sets_that_fit(&key);
        assert_eq!(
            pool_capacity(key.min_pool_sets(), 0, max_sets, [2, 4]),
            POOL_MIN_SETS
        );
        assert_eq!(
            pool_capacity(key.min_pool_sets(), 10_000, max_sets, [2, 4]),
            POOL_MAX_SETS
        );
        assert_eq!(key.update_after_bind_descriptors(POOL_MAX_SETS), 0);
    }

    /// A driver that, like Mali's, refuses a pool after a number of allocations until the pool is
    /// reset, however many of its sets were freed.
    #[derive(Default)]
    struct FragmentingDriver {
        allocations_until_refusal: u32,
        last_handle: u64,
        pools: HashMap<vk::DescriptorPool, FragmentingPool>,
        resets: u32,
    }

    #[derive(Default)]
    struct FragmentingPool {
        allocations_since_reset: u32,
        live_sets: HashSet<vk::DescriptorSet>,
    }

    std::thread_local! {
        static DRIVER: RefCell<FragmentingDriver> = RefCell::default();
    }

    fn with_driver<T>(action: impl FnOnce(&mut FragmentingDriver) -> T) -> T {
        DRIVER.with_borrow_mut(action)
    }

    unsafe extern "system" fn create_pool(
        _: vk::Device,
        info: *const vk::DescriptorPoolCreateInfo<'_>,
        _: *const vk::AllocationCallbacks<'_>,
        pool: *mut vk::DescriptorPool,
    ) -> vk::Result {
        if unsafe { (*info).pool_size_count } == 0 {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        with_driver(|driver| {
            driver.last_handle += 1;
            let created = vk::DescriptorPool::from_raw(driver.last_handle);
            driver.pools.insert(created, FragmentingPool::default());
            unsafe { pool.write(created) };
        });
        vk::Result::SUCCESS
    }

    unsafe extern "system" fn destroy_pool(
        _: vk::Device,
        pool: vk::DescriptorPool,
        _: *const vk::AllocationCallbacks<'_>,
    ) {
        with_driver(|driver| driver.pools.remove(&pool));
    }

    unsafe extern "system" fn reset_pool(
        _: vk::Device,
        pool: vk::DescriptorPool,
        _: vk::DescriptorPoolResetFlags,
    ) -> vk::Result {
        with_driver(|driver| {
            driver.resets += 1;
            driver.pools.insert(pool, FragmentingPool::default());
        });
        vk::Result::SUCCESS
    }

    unsafe extern "system" fn allocate_sets(
        _: vk::Device,
        info: *const vk::DescriptorSetAllocateInfo<'_>,
        sets: *mut vk::DescriptorSet,
    ) -> vk::Result {
        with_driver(|driver| {
            let pool = driver
                .pools
                .get_mut(unsafe { &(*info).descriptor_pool })
                .unwrap();
            if pool.allocations_since_reset == driver.allocations_until_refusal {
                return vk::Result::ERROR_FRAGMENTED_POOL;
            }
            pool.allocations_since_reset += 1;
            driver.last_handle += 1;
            let set = vk::DescriptorSet::from_raw(driver.last_handle);
            pool.live_sets.insert(set);
            unsafe { sets.write(set) };
            vk::Result::SUCCESS
        })
    }

    unsafe extern "system" fn free_sets(
        _: vk::Device,
        pool: vk::DescriptorPool,
        _: u32,
        sets: *const vk::DescriptorSet,
    ) -> vk::Result {
        let was_live = with_driver(|driver| {
            let pool = driver.pools.get_mut(&pool).unwrap();
            pool.live_sets.remove(unsafe { &*sets })
        });
        if was_live {
            vk::Result::SUCCESS
        } else {
            vk::Result::ERROR_UNKNOWN
        }
    }

    fn device_refusing_pools_after(allocations_until_refusal: u32) -> ash::Device {
        with_driver(|driver| {
            *driver = FragmentingDriver {
                allocations_until_refusal,
                ..FragmentingDriver::default()
            }
        });
        let load = |name: &core::ffi::CStr| -> *const c_void {
            match name.to_bytes() {
                b"vkCreateDescriptorPool" => create_pool as *const c_void,
                b"vkDestroyDescriptorPool" => destroy_pool as *const c_void,
                b"vkResetDescriptorPool" => reset_pool as *const c_void,
                b"vkAllocateDescriptorSets" => allocate_sets as *const c_void,
                b"vkFreeDescriptorSets" => free_sets as *const c_void,
                _ => ptr::null(),
            }
        };
        unsafe { ash::Device::load_with(load, vk::Device::from_raw(1)) }
    }

    fn layout(counts: DescriptorCounts, contains_binding_arrays: bool) -> BindGroupLayout {
        BindGroupLayout {
            raw: vk::DescriptorSetLayout::from_raw(1),
            desc_count: counts,
            entries: Box::default(),
            binding_map: Vec::new(),
            contains_binding_arrays,
        }
    }

    #[test]
    fn sets_are_allocated_past_pools_the_driver_calls_fragmented() {
        for binding_arrays in [false, true] {
            let device = device_refusing_pools_after(3);
            let layout = layout(bindless_key().counts, binding_arrays);
            let mut allocator = DescriptorAllocator::new(
                INTEL_WINDOWS_MAX_UPDATE_AFTER_BIND_DESCRIPTORS_IN_ALL_POOLS,
            );
            allocator.register_layout(&device, &layout).unwrap();
            for _ in 0..4 {
                let sets = (0..8)
                    .map(|_| unsafe { allocator.alloc(&device, &layout) }.unwrap())
                    .collect::<Vec<_>>();
                let live_sets = with_driver(|driver| {
                    let pools = driver.pools.values();
                    pools.map(|pool| pool.live_sets.len()).sum::<usize>()
                });
                assert_eq!(live_sets, sets.len());
                for set in sets {
                    unsafe { allocator.free(&device, set) };
                }
            }
            assert!(with_driver(|driver| driver.resets) > 0);
            allocator.unregister_layout(&device, &layout);
            assert!(with_driver(|driver| driver.pools.is_empty()));
            assert_eq!(
                allocator
                    .update_after_bind_pool_budget
                    .descriptors_in_all_pools,
                0
            );
        }
    }

    #[test]
    fn a_driver_refusing_even_a_fresh_pool_is_out_of_memory() {
        let device = device_refusing_pools_after(0);
        let layout = layout(bindless_key().counts, true);
        let mut allocator =
            DescriptorAllocator::new(INTEL_WINDOWS_MAX_UPDATE_AFTER_BIND_DESCRIPTORS_IN_ALL_POOLS);
        allocator.register_layout(&device, &layout).unwrap();
        for _ in 0..2 {
            assert!(matches!(
                unsafe { allocator.alloc(&device, &layout) },
                Err(crate::DeviceError::OutOfMemory)
            ));
            assert_eq!(with_driver(|driver| driver.pools.len()), 1);
        }
        allocator.unregister_layout(&device, &layout);
        assert_eq!(
            allocator
                .update_after_bind_pool_budget
                .descriptors_in_all_pools,
            0
        );
    }

    #[test]
    fn a_layout_without_descriptors_gets_a_pool_older_drivers_accept() {
        let device = device_refusing_pools_after(u32::MAX);
        let layout = layout(DescriptorCounts::default(), false);
        let mut allocator = DescriptorAllocator::new(0);
        allocator.register_layout(&device, &layout).unwrap();
        let set = unsafe { allocator.alloc(&device, &layout) }.unwrap();
        unsafe { allocator.free(&device, set) };
        allocator.unregister_layout(&device, &layout);
    }
}
