//! SDF shapes and materials: batched per pipeline, with the render targets their materials read.

use super::*;

/// A run of SDF shapes of one pipeline and one target, waiting to be cut into uniform-sized batches.
pub(super) struct PendingSdf {
    pub(super) key: u64,
    pub(super) wgsl: Option<orbital_canvas_base::shaders::Wgsl>,
    pub(super) instances: Vec<crate::sdf::SdfInstance>,
    pub(super) reads: SdfReads,
}

type TargetSlots = [Option<crate::render_target::TargetTexture>; 4];

/// The render targets a material samples (`target_a..target_d`, `None` when it names none) and whether its sampler
/// repeats.
#[derive(Clone, Default)]
pub(super) struct SdfReads {
    pub(super) targets: Option<Box<TargetSlots>>,
    pub(super) repeat: bool,
}

impl SdfReads {
    fn same(&self, other: &Self) -> bool {
        self.repeat == other.repeat && self.serials() == other.serials()
    }

    fn target(&self, slot: usize) -> Option<&crate::render_target::TargetTexture> {
        self.targets.as_ref()?[slot].as_ref()
    }

    fn serials(&self) -> [Option<u64>; 4] {
        std::array::from_fn(|i| self.target(i).map(|t| t.serial))
    }

    pub(super) fn views(&self) -> [Option<&wgpu::TextureView>; 4] {
        std::array::from_fn(|i| self.target(i).map(|t| &t.view))
    }
}

impl SharedDeviceRenderer {
    /// Merge adjacent SDF runs of one pipeline and one target (nothing is drawn between them, so z-order holds),
    /// compile each pipeline once, and bind each batch of up to [`crate::sdf::MAX_INSTANCES`] shapes.
    pub(super) fn finalize_sdf(
        &mut self,
        draws: Vec<Draw>,
        packet: &GameRenderPacket,
    ) -> Vec<Draw> {
        let mut out: Vec<Draw> = Vec::with_capacity(draws.len());
        let mut pending: Option<PendingSdf> = None;
        for draw in draws {
            match draw {
                Draw::SdfRun {
                    key,
                    wgsl,
                    mut instances,
                    reads,
                } => match pending.take() {
                    Some(mut run)
                        if run.key == key
                            && run.reads.same(&reads) =>
                    {
                        run.instances.append(&mut instances);
                        pending = Some(run);
                    }
                    other => {
                        if let Some(run) = other {
                            self.bind_sdf(run, packet, &mut out);
                        }
                        pending = Some(PendingSdf {
                            key,
                            wgsl,
                            instances,
                            reads,
                        });
                    }
                },
                other => {
                    if let Some(run) = pending.take() {
                        self.bind_sdf(run, packet, &mut out);
                    }
                    out.push(other);
                }
            }
        }
        if let Some(run) = pending {
            self.bind_sdf(run, packet, &mut out);
        }
        out
    }

    pub(super) fn bind_sdf(
        &mut self,
        run: PendingSdf,
        packet: &GameRenderPacket,
        out: &mut Vec<Draw>,
    ) {
        let (device, queue, format) = (self.device.clone(), self.queue.clone(), self.format);
        let pass = self
            .sdf
            .get_or_insert_with(|| crate::sdf::SdfPass::new(&device, format));
        match pass.ensure(&device, run.key, run.wgsl.as_deref(), self.new_materials_per_frame) {
            Ok(true) => {}
            Ok(false) => {
                self.materials_pending = true;
                return;
            }
            Err(error) => {
                tracing::error!(target: "almadar::game_renderer", %error, "sdf material not drawn");
                self.material_error = Some(error);
                return;
            }
        }
        let header = crate::sdf::frame_header(
            (packet.width, packet.height),
            packet.time_ms,
            packet.pointer,
            packet.scroll,
        );
        let aux = pass.aux_group(
            &device,
            &queue,
            header,
            None,
            run.reads.views(),
            run.reads.repeat,
        );
        for chunk in crate::sdf::batches(&run.instances) {
            let bind_group = pass.bind_group(&device, &queue, chunk);
            out.push(Draw::Sdf {
                key: run.key,
                bind_group,
                aux: aux.clone(),
                count: chunk.len() as u32,
            });
        }
    }

    /// The render targets a material names (the first four), as the reader resolving now sees them.
    pub(super) fn material_target(
        &self,
        material: Option<&orbital_canvas_base::packet::SdfMaterial>,
    ) -> SdfReads {
        let mut reads = SdfReads::default();
        if let Some(m) = material {
            if !m.targets.is_empty() {
                let mut slots = Box::new(TargetSlots::default());
                for (slot, id) in slots.iter_mut().zip(&m.targets) {
                    *slot = self.targets.read(id);
                }
                reads.targets = Some(slots);
            }
            reads.repeat = m.wrap == orbital_canvas_base::packet::SdfWrap::Repeat;
        }
        reads
    }
}
