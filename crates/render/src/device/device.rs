//! The one process-wide wgpu device: canvas painting and the `gpu/*` answerer share it.

use crate::{RendererError, Result};
use std::sync::{Arc, Mutex, MutexGuard};

/// A device, its queue and the features it was opened with.
#[derive(Clone)]
pub struct SharedDevice {
    /// The instance that opened the device; `None` when a host registered a device it already owned.
    pub instance: Option<wgpu::Instance>,
    /// The adapter that opened the device; `None` for a registered device.
    pub adapter: Option<wgpu::Adapter>,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub features: wgpu::Features,
}

static SLOT: Mutex<Option<SharedDevice>> = Mutex::new(None);

fn slot() -> MutexGuard<'static, Option<SharedDevice>> {
    SLOT.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Features canvas asks for when the adapter has them; everything else stays off. A window that shares its device opens
/// it with these too.
pub const WANTED_FEATURES: wgpu::Features = wgpu::Features::TIMESTAMP_QUERY
    .union(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS)
    .union(wgpu::Features::FLOAT32_FILTERABLE);

/// What a `gpu/device-open` states on top of the downlevel defaults; limit names are `DEVICE_LIMITS`.
#[derive(Debug, Clone, Default)]
pub struct DeviceNeeds {
    pub features: Vec<(String, wgpu::Features)>,
    pub limits: Vec<(String, u64)>,
}

enum Knob<'a> {
    Small(&'a mut u32),
    Big(&'a mut u64),
}

fn knob<'a>(limits: &'a mut wgpu::Limits, name: &str) -> Result<Knob<'a>> {
    Ok(match name {
        "maxStorageBuffersPerShaderStage" => {
            Knob::Small(&mut limits.max_storage_buffers_per_shader_stage)
        }
        "maxComputeWorkgroupStorageSize" => {
            Knob::Small(&mut limits.max_compute_workgroup_storage_size)
        }
        "maxStorageBufferBindingSize" => Knob::Small(&mut limits.max_storage_buffer_binding_size),
        "maxBufferSize" => Knob::Big(&mut limits.max_buffer_size),
        "maxComputeInvocationsPerWorkgroup" => {
            Knob::Small(&mut limits.max_compute_invocations_per_workgroup)
        }
        "maxComputeWorkgroupSizeX" => Knob::Small(&mut limits.max_compute_workgroup_size_x),
        "maxComputeWorkgroupSizeY" => Knob::Small(&mut limits.max_compute_workgroup_size_y),
        "maxComputeWorkgroupSizeZ" => Knob::Small(&mut limits.max_compute_workgroup_size_z),
        "maxComputeWorkgroupsPerDimension" => {
            Knob::Small(&mut limits.max_compute_workgroups_per_dimension)
        }
        other => {
            return Err(RendererError::Unsupported(format!(
                "unknown limit `{other}`"
            )))
        }
    })
}

fn limit(limits: &wgpu::Limits, name: &str) -> Result<u64> {
    Ok(match knob(&mut limits.clone(), name)? {
        Knob::Small(value) => u64::from(*value),
        Knob::Big(value) => *value,
    })
}

impl DeviceNeeds {
    /// `base` raised to the stated limits, never lowered; refused when the adapter cannot reach one.
    fn raised(&self, mut base: wgpu::Limits, adapter: &wgpu::Limits) -> Result<wgpu::Limits> {
        for (name, stated) in &self.limits {
            let most = limit(adapter, name)?;
            let refused = || {
                RendererError::Unsupported(format!(
                    "this host cannot give `{name}` {stated}; its adapter has {most}"
                ))
            };
            if *stated > most {
                return Err(refused());
            }
            match knob(&mut base, name)? {
                Knob::Small(value) => {
                    *value = (*value).max(u32::try_from(*stated).map_err(|_| refused())?)
                }
                Knob::Big(value) => *value = (*value).max(*stated),
            }
        }
        Ok(base)
    }

    /// The features to request: canvas's own where the adapter has them, plus every stated one.
    fn required_features(&self, adapter: wgpu::Features) -> Result<wgpu::Features> {
        let mut required = adapter & WANTED_FEATURES;
        for (name, needs) in &self.features {
            if !adapter.contains(*needs) {
                return Err(RendererError::Unsupported(format!(
                    "this host has no `{name}`"
                )));
            }
            required |= *needs;
        }
        Ok(required)
    }

    /// Whether a device that is already open has everything stated.
    fn met_by(&self, features: wgpu::Features, limits: &wgpu::Limits) -> Result<()> {
        for (name, needs) in &self.features {
            if !features.contains(*needs) {
                return Err(RendererError::Unsupported(format!(
                    "the open device has no `{name}`"
                )));
            }
        }
        for (name, stated) in &self.limits {
            let has = limit(limits, name)?;
            if *stated > has {
                return Err(RendererError::Unsupported(format!(
                    "the open device has `{name}` {has}, less than the {stated} stated"
                )));
            }
        }
        Ok(())
    }
}

fn new_instance() -> wgpu::Instance {
    // the shared slot is WebGPU in a browser; a page without it gets a WebGL2 device per canvas instead (web3d)
    #[cfg(target_arch = "wasm32")]
    let backends = wgpu::Backends::BROWSER_WEBGPU;
    #[cfg(not(target_arch = "wasm32"))]
    let backends = wgpu::Backends::all();
    wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends,
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        backend_options: wgpu::BackendOptions::default(),
    })
}

async fn open_async(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'static>>,
    needs: &DeviceNeeds,
) -> Result<SharedDevice> {
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: surface,
            force_fallback_adapter: false,
        })
        .await
        .map_err(|_| RendererError::NoAdapter)?;

    let required_features = needs.required_features(adapter.features())?;
    let required_limits = needs.raised(
        wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
        &adapter.limits(),
    )?;
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            required_features,
            required_limits,
            label: Some("orbital-canvas"),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        })
        .await
        .map_err(|e| RendererError::DeviceRequestFailed(e.to_string()))?;

    let features = device.features();
    Ok(SharedDevice {
        instance: Some(instance.clone()),
        adapter: Some(adapter),
        device: Arc::new(device),
        queue: Arc::new(queue),
        features,
    })
}

fn open(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'static>>,
) -> Result<SharedDevice> {
    pollster::block_on(open_async(instance, surface, &DeviceNeeds::default()))
}

/// Hand the slot a device the host already owns (the desktop window). Fails when the slot is taken.
pub fn register_device(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Result<()> {
    let mut guard = slot();
    if guard.is_some() {
        return Err(RendererError::DeviceRequestFailed(
            "a shared device is already in place".into(),
        ));
    }
    let features = device.features();
    *guard = Some(SharedDevice {
        instance: None,
        adapter: None,
        device,
        queue,
        features,
    });
    Ok(())
}

/// The registered device, or the one canvas opens now (compute-capable limits, adapter texture resolution).
#[cfg(not(target_arch = "wasm32"))]
pub fn shared_device() -> Result<SharedDevice> {
    pollster::block_on(shared_device_async())
}

/// [`shared_device`] for a host that cannot block (a browser awaits the adapter and device requests).
pub async fn shared_device_async() -> Result<SharedDevice> {
    shared_device_meeting(&DeviceNeeds::default()).await
}

/// The shared device, opened with `needs` when none is open; an open one that lacks any of them is refused.
pub async fn shared_device_meeting(needs: &DeviceNeeds) -> Result<SharedDevice> {
    let existing = slot().clone();
    let shared = match existing {
        Some(shared) => shared,
        None => {
            let opened = open_async(&new_instance(), None, needs).await?;
            slot().get_or_insert(opened).clone()
        }
    };
    needs.met_by(shared.features, &shared.device.limits())?;
    Ok(shared)
}

/// The instance a platform surface must be created on: the shared slot's own when the slot is open (its adapter
/// belongs to that instance and no other), else `fresh` (the platform's backend choice), which then opens the slot.
pub fn instance_for_surface(fresh: impl FnOnce() -> wgpu::Instance) -> wgpu::Instance {
    match slot().as_ref().and_then(|shared| shared.instance.clone()) {
        Some(instance) => instance,
        None => fresh(),
    }
}

/// The slot for a `Canvas` that owns `instance` (and maybe a surface): reuse the slot, or open on that instance so
/// the adapter is compatible with the surface. The slot outlives the Canvas, so mobile surface recreation keeps it.
pub fn acquire(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'static>>,
) -> Result<SharedDevice> {
    let mut guard = slot();
    if let Some(existing) = guard.as_ref() {
        return Ok(existing.clone());
    }
    let opened = open(instance, surface)?;
    *guard = Some(opened.clone());
    Ok(opened)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use orbital_core_base::gpu::DEVICE_LIMITS;

    fn states(limits: &[(&str, u64)]) -> DeviceNeeds {
        DeviceNeeds {
            features: Vec::new(),
            limits: limits.iter().map(|(n, v)| (n.to_string(), *v)).collect(),
        }
    }

    #[test]
    fn every_device_limit_name_reaches_a_wgpu_limit() {
        let limits = wgpu::Limits::default();
        for name in DEVICE_LIMITS {
            assert!(limit(&limits, name).is_ok(), "{name}");
        }
    }

    #[test]
    fn a_stated_limit_raises_the_default_and_never_lowers_it() {
        let base = wgpu::Limits::downlevel_defaults();
        let adapter = wgpu::Limits::default();
        let raised = states(&[
            ("maxStorageBuffersPerShaderStage", 8),
            ("maxComputeWorkgroupsPerDimension", 1),
        ])
        .raised(base.clone(), &adapter)
        .expect("within the adapter");
        assert_eq!(raised.max_storage_buffers_per_shader_stage, 8);
        assert_eq!(
            raised.max_compute_workgroups_per_dimension,
            base.max_compute_workgroups_per_dimension
        );
        assert_eq!(raised.max_buffer_size, base.max_buffer_size);
    }

    #[test]
    fn a_limit_or_feature_past_the_adapter_is_refused_by_name() {
        let adapter = wgpu::Limits::default();
        let refused = states(&[("maxBufferSize", adapter.max_buffer_size + 1)])
            .raised(wgpu::Limits::downlevel_defaults(), &adapter)
            .expect_err("past the adapter");
        assert!(matches!(refused, RendererError::Unsupported(_)));
        assert!(refused.to_string().contains("maxBufferSize"), "{refused}");
        let needs = DeviceNeeds {
            features: vec![("shader-f16".into(), wgpu::Features::SHADER_F16)],
            limits: Vec::new(),
        };
        let refused = needs
            .required_features(wgpu::Features::empty())
            .expect_err("no such feature");
        assert!(refused.to_string().contains("shader-f16"), "{refused}");
        assert!(needs
            .required_features(wgpu::Features::SHADER_F16)
            .expect("the adapter has it")
            .contains(wgpu::Features::SHADER_F16));
    }

    #[test]
    fn an_open_device_that_lacks_a_stated_limit_or_feature_is_refused_by_name() {
        let has = wgpu::Limits::downlevel_defaults();
        let none = wgpu::Features::empty();
        assert!(DeviceNeeds::default().met_by(none, &has).is_ok());
        assert!(states(&[("maxStorageBuffersPerShaderStage", 4)])
            .met_by(none, &has)
            .is_ok());
        let refused = states(&[("maxStorageBuffersPerShaderStage", 5)])
            .met_by(none, &has)
            .expect_err("more than the device has");
        assert!(
            refused
                .to_string()
                .contains("maxStorageBuffersPerShaderStage"),
            "{refused}"
        );
        let needs = DeviceNeeds {
            features: vec![("subgroups".into(), wgpu::Features::SUBGROUP)],
            limits: Vec::new(),
        };
        let refused = needs.met_by(none, &has).expect_err("feature not opened");
        assert!(refused.to_string().contains("subgroups"), "{refused}");
    }

    #[test]
    fn a_surface_is_created_on_the_open_slot_instance_and_opens_a_fresh_one_only_when_the_slot_is_empty(
    ) {
        let Ok(opened) = shared_device() else {
            eprintln!("no GPU adapter on this host; the slot cannot open");
            return;
        };
        let mut fresh_called = false;
        let _instance = instance_for_surface(|| {
            fresh_called = true;
            new_instance()
        });
        assert_eq!(
            fresh_called,
            opened.instance.is_none(),
            "an open slot with an instance hands that instance out, never a second one"
        );
    }
}
