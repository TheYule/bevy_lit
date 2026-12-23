use bevy::{
    asset::{AssetEventSystems, embedded_asset, load_embedded_asset},
    core_pipeline::FullscreenShader,
    ecs::system::{SystemParamItem, lifetimeless::SRes},
    extract::MainEntityHashSet,
    math::{Affine3A, FloatOrd},
    mesh::{Mesh2d, MeshVertexBufferLayoutRef},
    platform::collections::{HashMap, HashSet},
    prelude::*,
    render::{
        Extract, Render, RenderApp, RenderStartup, RenderSystems,
        batching::{GetBatchData, no_gpu_preprocessing::batch_and_prepare_sorted_render_phase},
        camera::{DirtySpecializationSystems, DirtySpecializations, PendingQueues},
        mesh::{
            MeshMetadataFallbackBuffer, RenderMesh, RenderMeshBufferInfo,
            allocator::{ElementClass, MeshAllocationKey, MeshAllocator},
        },
        render_asset::{RenderAssets, prepare_assets},
        render_phase::{
            AddRenderCommand, DrawFunctions, PhaseItem, PhaseItemExtraIndex, RenderCommand,
            RenderCommandResult, SetItemPipeline, TrackedRenderPass, ViewSortedRenderPhases,
        },
        render_resource::{
            BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
            CachedRenderPipelineId, ColorTargetState, ColorWrites, DynamicUniformBuffer,
            FragmentState, PipelineCache, RenderPipelineDescriptor, SamplerBindingType,
            ShaderStages, SpecializedMeshPipeline, SpecializedMeshPipelineError,
            SpecializedMeshPipelines, TextureFormat, TextureSampleType,
            binding_types::{sampler, texture_2d, uniform_buffer},
        },
        renderer::{RenderDevice, RenderQueue},
        sync_world::{MainEntity, MainEntityHashMap},
        texture::{FallbackImage, GpuImage},
        view::{ExtractedView, RenderVisibleEntities, RetainedViewEntity},
    },
    sprite::Anchor,
    sprite_render::{
        EntitiesNeedingSpecialization, Mesh2dBindGroup, Mesh2dPipeline, Mesh2dPipelineKey,
        Mesh2dTransforms, Mesh2dUniform, MeshFlags, SetMesh2dViewBindGroup, ViewKeyCache,
        init_mesh_2d_pipeline,
    },
    utils::Parallel,
};

use crate::{
    occlusion::LightOccluder2d,
    render::{
        Lighting2dRenderResources, VoronoiPhase, VoronoiTextures, extract_light2d_phases,
        prepare_lighting_textures,
    },
};

pub struct Voronoi2dPlugin;
impl Plugin for Voronoi2dPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "mask.wesl");
        embedded_asset!(app, "flood_seed.wesl");
        embedded_asset!(app, "flood.wesl");

        app.init_resource::<EntitiesNeedingSpecialization<LightOccluder2d>>()
            .add_systems(
                PostUpdate,
                check_occluders_needing_specialization.after(AssetEventSystems),
            );

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };

        render_app
            .init_resource::<SpecializedMeshPipelines<MaskPipeline>>()
            .init_resource::<SpecializedMaskPipelineCache>()
            .init_resource::<RenderOccluderInstances>()
            .init_resource::<MaskMaterialBindGroups>()
            .init_resource::<DrawFunctions<VoronoiPhase>>()
            .init_resource::<PendingMaskQueues>()
            .init_resource::<FloodStepUniforms>()
            .add_render_command::<VoronoiPhase, DrawMaskMesh>()
            .add_systems(
                ExtractSchedule,
                (
                    extract_occluder_specialization
                        .in_set(DirtySpecializationSystems::CheckForChanges),
                    extract_occluder_specializations_removed
                        .in_set(DirtySpecializationSystems::CheckForRemovals),
                    extract_voronoi_occluders,
                )
                    .after(extract_light2d_phases),
            )
            .add_systems(
                RenderStartup,
                (
                    init_mask_pipeline.after(init_mesh_2d_pipeline),
                    init_flood_pipeline,
                ),
            )
            .add_systems(
                Render,
                (
                    prepare_pending_mask_queues.in_set(RenderSystems::Specialize),
                    specialize_mask_meshes
                        .in_set(RenderSystems::Specialize)
                        .after(prepare_assets::<RenderMesh>)
                        .after(prepare_pending_mask_queues),
                    queue_mask_meshes
                        .in_set(RenderSystems::QueueMeshes)
                        .after(prepare_assets::<RenderMesh>),
                    batch_and_prepare_sorted_render_phase::<VoronoiPhase, MaskPipeline>
                        .in_set(RenderSystems::PrepareResources),
                    prepare_mask_material_bind_groups.in_set(RenderSystems::PrepareBindGroups),
                    prepare_flood_step_uniforms
                        .in_set(RenderSystems::PrepareResources)
                        .after(prepare_lighting_textures),
                ),
            );
    }

    fn finish(&self, app: &mut App) {
        let quad_mesh = app
            .world_mut()
            .resource_mut::<Assets<Mesh>>()
            .add(Rectangle::default());
        let quad_id = quad_mesh.id();
        app.insert_resource(OccluderQuadMeshHandle(quad_mesh));

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app.insert_resource(OccluderQuadMesh(quad_id));
        }
    }
}

pub fn check_occluders_needing_specialization(
    needs_specialization: Query<
        Entity,
        (
            Or<(
                Changed<Mesh2d>,
                AssetChanged<Mesh2d>,
                Changed<LightOccluder2d>,
                AssetChanged<LightOccluder2d>,
                Changed<Sprite>,
            )>,
            With<LightOccluder2d>,
        ),
    >,
    mut par_local: Local<Parallel<Vec<Entity>>>,
    mut entities_needing_specialization: ResMut<EntitiesNeedingSpecialization<LightOccluder2d>>,
    mut removed_mesh_2d_components: RemovedComponents<Mesh2d>,
    mut removed_sprite_components: RemovedComponents<Sprite>,
    mut removed_mask_components: RemovedComponents<LightOccluder2d>,
) {
    entities_needing_specialization.changed.clear();
    entities_needing_specialization.removed.clear();

    needs_specialization
        .par_iter()
        .for_each(|entity| par_local.borrow_local_mut().push(entity));

    par_local.drain_into(&mut entities_needing_specialization.changed);

    for entity in removed_mesh_2d_components
        .read()
        .chain(removed_sprite_components.read())
        .chain(removed_mask_components.read())
    {
        entities_needing_specialization.removed.push(entity);
    }
}

/// Temporarily stores voronoi meshes that couldn't be specialized yet because
/// their mesh/material hadn't loaded.
///
/// See the documentation for [`PendingQueues`] for more information.
#[derive(Default, Deref, DerefMut, Resource)]
pub struct PendingMaskQueues(pub PendingQueues);

pub fn prepare_pending_mask_queues(
    mut pending_mask_queues: ResMut<PendingMaskQueues>,
    views: Query<&ExtractedView>,
) {
    let mut all_views: HashSet<RetainedViewEntity> = HashSet::default();
    for view in &views {
        all_views.insert(view.retained_view_entity);
        pending_mask_queues.prepare_for_new_frame(view.retained_view_entity);
    }
    pending_mask_queues.expire_stale_views(&all_views);
}

pub fn extract_occluder_specialization(
    entities_needing_specialization: Extract<Res<EntitiesNeedingSpecialization<LightOccluder2d>>>,
    mut dirty_specializations: ResMut<DirtySpecializations>,
) {
    for entity in entities_needing_specialization.changed.iter() {
        dirty_specializations
            .changed_renderables
            .insert(MainEntity::from(*entity));
    }
}

/// Drains entities that need their specializations removed into the
/// [`DirtySpecializations`] table.
pub fn extract_occluder_specializations_removed(
    entities_needing_specialization: Extract<Res<EntitiesNeedingSpecialization<LightOccluder2d>>>,
    mut dirty_specializations: ResMut<DirtySpecializations>,
) {
    for entity in entities_needing_specialization.removed.iter() {
        dirty_specializations
            .removed_renderables
            .insert(MainEntity::from(*entity));
    }
}

pub struct RenderOccluderInstance {
    pub transforms: Mesh2dTransforms,
    pub mesh_asset_id: AssetId<Mesh>,
    pub alpha_mask: AssetId<Image>,
}

#[derive(Resource, Deref, DerefMut, Default)]
pub struct RenderOccluderInstances(MainEntityHashMap<RenderOccluderInstance>);

fn sprite_world_size(
    sprite: &Sprite,
    images: &Assets<Image>,
    atlas_layouts: &Assets<TextureAtlasLayout>,
) -> Option<Vec2> {
    if let Some(custom_size) = sprite.custom_size {
        return Some(custom_size);
    }

    if let Some(rect) = sprite.rect {
        return Some(rect.size());
    }

    if let Some(atlas) = &sprite.texture_atlas
        && let Some(layout) = atlas_layouts.get(&atlas.layout)
        && let Some(rect) = layout.textures.get(atlas.index)
    {
        return Some(rect.size().as_vec2());
    }

    images.get(&sprite.image).map(Image::size_f32)
}

#[derive(Resource)]
struct OccluderQuadMeshHandle(#[expect(dead_code)] Handle<Mesh>);

#[derive(Resource, Deref)]
struct OccluderQuadMesh(AssetId<Mesh>);

fn extract_voronoi_occluders(
    mut render_occluders: ResMut<RenderOccluderInstances>,
    occluder_quad: Res<OccluderQuadMesh>,
    images: Extract<Res<Assets<Image>>>,
    atlas_layouts: Extract<Res<Assets<TextureAtlasLayout>>>,
    query: Extract<
        Query<(
            Entity,
            &ViewVisibility,
            &GlobalTransform,
            &LightOccluder2d,
            Option<&Mesh2d>,
            Option<(&Sprite, Option<&Anchor>)>,
        )>,
    >,
) {
    render_occluders.clear();

    for (entity, view_visibility, transform, occluder, mesh_opt, sprite_opt) in &query {
        if !view_visibility.get() {
            continue;
        }

        let (mesh_asset_id, world_from_local) = if let Some((sprite, anchor)) = sprite_opt {
            // Non-zero fallback while the image is loading avoids NaN in inverse_transpose_3x3().
            let size =
                sprite_world_size(sprite, &images, &atlas_layouts).unwrap_or(Vec2::splat(1e-6));
            let anchor_vec = anchor.map_or(Vec2::ZERO, Anchor::as_vec);
            let flip_scale = Vec2::new(
                if sprite.flip_x { -1.0 } else { 1.0 },
                if sprite.flip_y { -1.0 } else { 1.0 },
            );
            let local_affine = Affine3A::from_scale_rotation_translation(
                (size * flip_scale).extend(1.0),
                Quat::IDENTITY,
                (-anchor_vec * size).extend(0.0),
            );
            (**occluder_quad, transform.affine() * local_affine)
        } else if let Some(mesh) = mesh_opt {
            (mesh.id(), transform.affine())
        } else {
            continue;
        };

        render_occluders.insert(
            entity.into(),
            RenderOccluderInstance {
                transforms: Mesh2dTransforms {
                    world_from_local: world_from_local.into(),
                    flags: MeshFlags::empty().bits(),
                },
                mesh_asset_id,
                alpha_mask: occluder.into(),
            },
        );
    }
}

#[derive(Resource)]
pub struct MaskPipeline {
    pub mesh_pipeline: Mesh2dPipeline,
    pub material_layout: BindGroupLayoutDescriptor,
    pub shader: Handle<Shader>,
}

impl SpecializedMeshPipeline for MaskPipeline {
    type Key = Mesh2dPipelineKey;

    fn specialize(
        &self,
        key: Self::Key,
        layout: &MeshVertexBufferLayoutRef,
    ) -> Result<RenderPipelineDescriptor, SpecializedMeshPipelineError> {
        let mut descriptor = self.mesh_pipeline.specialize(key, layout)?;
        // Disable backface culling so flipped sprites (negative scale) still render.
        descriptor.primitive.cull_mode = None;

        let mut mesh_layout = descriptor.layout.clone();
        mesh_layout.push(self.material_layout.clone());

        Ok(RenderPipelineDescriptor {
            label: Some("mask_pipeline".into()),
            layout: mesh_layout,
            fragment: Some(FragmentState {
                shader: self.shader.clone(),
                shader_defs: vec![],
                entry_point: Some("fragment".into()),
                targets: vec![Some(ColorTargetState {
                    format: TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                constants: vec![],
            }),
            depth_stencil: None,
            multisample: Default::default(),
            ..descriptor
        })
    }
}

impl GetBatchData for MaskPipeline {
    type Param = (SRes<RenderOccluderInstances>, SRes<MeshAllocator>);
    type BatchCompareData = ();
    type BatchSetCompareData = ();
    type BufferData = Mesh2dUniform;

    fn get_batch_data(
        (occluder_instances, mesh_allocator): &SystemParamItem<Self::Param>,
        (_entity, main_entity): (Entity, MainEntity),
    ) -> Option<(
        Self::BufferData,
        Option<(Self::BatchSetCompareData, Self::BatchCompareData)>,
    )> {
        let instance = occluder_instances.get(&main_entity)?;
        let metadata_index = mesh_allocator
            .mesh_metadata_slice(&instance.mesh_asset_id)
            .map(|slice| slice.range.start);
        Some((
            Mesh2dUniform::from_components(
                &instance.transforms,
                Default::default(),
                0,
                metadata_index,
            ),
            None,
        ))
    }
}

pub fn init_mask_pipeline(
    mut commands: Commands,
    mesh_2d_pipeline: Res<Mesh2dPipeline>,
    asset_server: Res<AssetServer>,
) {
    commands.insert_resource(MaskPipeline {
        mesh_pipeline: mesh_2d_pipeline.clone(),
        shader: load_embedded_asset!(asset_server.as_ref(), "mask.wesl"),
        material_layout: BindGroupLayoutDescriptor::new(
            "mask_material_bind_group_layout",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::FRAGMENT,
                (
                    texture_2d(TextureSampleType::Float { filterable: true }),
                    sampler(SamplerBindingType::Filtering),
                ),
            ),
        ),
    });
}

#[derive(Resource, Default, Deref, DerefMut)]
pub struct SpecializedMaskPipelineCache(
    pub HashMap<RetainedViewEntity, MainEntityHashMap<CachedRenderPipelineId>>,
);

pub fn specialize_mask_meshes(
    render_meshes: Res<RenderAssets<RenderMesh>>,
    pipeline_cache: Res<PipelineCache>,
    mut mask_pipelines: ResMut<SpecializedMeshPipelines<MaskPipeline>>,
    mask_pipeline: Res<MaskPipeline>,
    view_key_cache: Res<ViewKeyCache>,
    views: Query<(&MainEntity, &ExtractedView, &RenderVisibleEntities)>,
    render_occluders: Res<RenderOccluderInstances>,
    dirty_specializations: Res<DirtySpecializations>,
    mut pending_mask_queues: ResMut<PendingMaskQueues>,
    mut specialized_material_pipeline_cache: ResMut<SpecializedMaskPipelineCache>,
) {
    if render_occluders.is_empty() {
        return;
    }

    for (view_entity, view, visible_entities) in &views {
        let view_specialized_material_pipeline_cache = specialized_material_pipeline_cache
            .entry(view.retained_view_entity)
            .or_default();

        let Some(visible_entities) = visible_entities.get::<LightOccluder2d>() else {
            continue;
        };

        // Remove cached pipeline IDs corresponding to entities that either
        // have been removed or need to be re-specialized.
        if dirty_specializations.must_wipe_specializations_for_view(view.retained_view_entity) {
            view_specialized_material_pipeline_cache.clear();
        } else {
            for &renderable_entity in dirty_specializations.iter_to_despecialize() {
                view_specialized_material_pipeline_cache.remove(&renderable_entity);
            }
        }

        let Some(view_pending_mask_queues) =
            pending_mask_queues.get_mut(&view.retained_view_entity)
        else {
            continue;
        };

        let Some(views_key) = view_key_cache.get(view_entity) else {
            // Defer dirty occluders until ViewKeyCache is populated for this view.
            for (render_entity, visible_entity) in dirty_specializations.iter_to_specialize(
                view.retained_view_entity,
                visible_entities,
                &view_pending_mask_queues.prev_frame,
            ) {
                if render_occluders.contains_key(visible_entity) {
                    view_pending_mask_queues
                        .current_frame
                        .insert((*render_entity, *visible_entity));
                }
            }
            continue;
        };
        let view_key = *views_key;

        // Now process all occluder meshes that need to be re-specialized.
        for (render_entity, visible_entity) in dirty_specializations.iter_to_specialize(
            view.retained_view_entity,
            visible_entities,
            &view_pending_mask_queues.prev_frame,
        ) {
            if view_specialized_material_pipeline_cache.contains_key(visible_entity) {
                continue;
            }

            let Some(occluder_instance) = render_occluders.get(visible_entity) else {
                // Entity doesn't have a light occluder. Skip it.
                continue;
            };

            let Some(mesh) = render_meshes.get(occluder_instance.mesh_asset_id) else {
                // We couldn't fetch the mesh, probably because it hasn't been
                // loaded yet. Add the entity to the list of pending mask meshes
                // and bail.
                view_pending_mask_queues
                    .current_frame
                    .insert((*render_entity, *visible_entity));
                continue;
            };

            let mesh_key = view_key | Mesh2dPipelineKey::from_bits_retain(mesh.key_bits.bits());

            let pipeline_id =
                mask_pipelines.specialize(&pipeline_cache, &mask_pipeline, mesh_key, &mesh.layout);
            let pipeline_id = match pipeline_id {
                Ok(id) => id,
                Err(err) => {
                    error!("{}", err);
                    continue;
                }
            };

            view_specialized_material_pipeline_cache.insert(*visible_entity, pipeline_id);
        }
    }
}

pub fn queue_mask_meshes(
    mask_draw_functions: Res<DrawFunctions<VoronoiPhase>>,
    render_meshes: Res<RenderAssets<RenderMesh>>,
    mut mask_render_phase: ResMut<ViewSortedRenderPhases<VoronoiPhase>>,
    views: Query<(&ExtractedView, &RenderVisibleEntities)>,
    render_occluders: Res<RenderOccluderInstances>,
    dirty_specializations: Res<DirtySpecializations>,
    mut pending_mask_queues: ResMut<PendingMaskQueues>,
    specialized_material_pipeline_cache: Res<SpecializedMaskPipelineCache>,
    mut mesh_instances_queued_this_iteration_scratch_space: Local<MainEntityHashSet>,
) {
    if render_occluders.is_empty() {
        return;
    }

    for (view, visible_entities) in &views {
        let Some(view_specialized_material_pipeline_cache) =
            specialized_material_pipeline_cache.get(&view.retained_view_entity)
        else {
            continue;
        };

        let Some(mask_phase) = mask_render_phase.get_mut(&view.retained_view_entity) else {
            continue;
        };

        let Some(visible_entities) = visible_entities.get::<LightOccluder2d>() else {
            continue;
        };

        let view_pending_mask_queues = pending_mask_queues
            .get_mut(&view.retained_view_entity)
            .expect(
            "View pending mask queues should have been created in `prepare_pending_mask_queues`",
        );

        let draw_mask_mesh = mask_draw_functions.read().id::<DrawMaskMesh>();

        // Remove entities that became invisible or fully lost their occluder from
        // the render phase. Entities that are also in `changed_renderables` are
        // switching and will be handled by the inline dequeue in the queue loop
        // below.
        for main_entity in visible_entities
            .removed_entities
            .iter()
            .map(|(_, main_entity)| main_entity)
            .chain(
                dirty_specializations
                    .removed_renderables
                    .iter()
                    .filter(|e| !dirty_specializations.changed_renderables.contains(*e)),
            )
        {
            mask_phase.remove(Entity::PLACEHOLDER, *main_entity);
        }

        // Now iterate over all newly-visible entities and those that need
        // specialization.
        for (render_entity, visible_entity) in dirty_specializations.iter_to_queue(
            view.retained_view_entity,
            visible_entities,
            &view_pending_mask_queues.prev_frame,
            &mut mesh_instances_queued_this_iteration_scratch_space,
        ) {
            let Some(pipeline_id) = view_specialized_material_pipeline_cache
                .get(visible_entity)
                .copied()
            else {
                continue;
            };

            let Some(occluder_instance) = render_occluders.get(visible_entity) else {
                continue;
            };
            let Some(mesh) = render_meshes.get(occluder_instance.mesh_asset_id) else {
                // We couldn't fetch the mesh, probably because it hasn't been
                // loaded yet. Add the entity to the list of pending mask meshes
                // and bail.
                view_pending_mask_queues
                    .current_frame
                    .insert((*render_entity, *visible_entity));
                continue;
            };

            // Remove old phase item before re-adding. This handles key changes
            // and is safe even if the entity wasn't previously queued.
            mask_phase.remove(Entity::PLACEHOLDER, *visible_entity);

            // Occluders persist between frames; the change-list `remove` above and
            // the per-removed-entity dequeue handle additions/removals.
            //
            // Like Bevy's `Transparent2d`, we use `Entity::PLACEHOLDER` as the
            // render entity so that `DirtySpecializations`-driven dequeues (which
            // only track main-world entities) match the stored item key.
            mask_phase.add_retained(VoronoiPhase {
                sort_key: FloatOrd(occluder_instance.transforms.world_from_local.translation.z),
                pipeline: pipeline_id,
                draw_function: draw_mask_mesh,
                entity: (Entity::PLACEHOLDER, *visible_entity),
                batch_range: 0..1,
                extra_index: PhaseItemExtraIndex::None,
                indexed: mesh.indexed(),
            });
        }
    }
}

#[derive(Resource, Deref, DerefMut, Default)]
pub struct MaskMaterialBindGroups(HashMap<AssetId<Image>, BindGroup>);

pub fn prepare_mask_material_bind_groups(
    render_device: Res<RenderDevice>,
    pipeline: Res<MaskPipeline>,
    render_resources: Res<Lighting2dRenderResources>,
    images: Res<RenderAssets<GpuImage>>,
    fallback_image: Res<FallbackImage>,
    render_occluders: Res<RenderOccluderInstances>,
    pipeline_cache: Res<PipelineCache>,
    mut bind_groups: ResMut<MaskMaterialBindGroups>,
) {
    // Only update bind groups for entities that have changed or are new
    bind_groups.clear();
    let layout = pipeline_cache.get_bind_group_layout(&pipeline.material_layout);

    for instance in render_occluders.values() {
        bind_groups.entry(instance.alpha_mask).or_insert_with(|| {
            let alpha_mask_image = images
                .get(instance.alpha_mask)
                .unwrap_or(&fallback_image.d2);

            render_device.create_bind_group(
                "mask_material_bind_group",
                &layout,
                &BindGroupEntries::sequential((
                    &alpha_mask_image.texture_view,
                    &render_resources.sampler,
                )),
            )
        });
    }
}

pub type DrawMaskMesh = (
    SetItemPipeline,
    SetMesh2dViewBindGroup<0>,
    SetOccluderMesh2dBindGroup<1>,
    SetMaskMaterialBindGroup<2>,
    DrawOccluderMesh,
);

pub struct SetOccluderMesh2dBindGroup<const I: usize>;
impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetOccluderMesh2dBindGroup<I> {
    type Param = (
        SRes<Mesh2dBindGroup>,
        SRes<RenderOccluderInstances>,
        SRes<MeshAllocator>,
        SRes<MeshMetadataFallbackBuffer>,
    );
    type ViewQuery = ();
    type ItemQuery = ();

    #[inline]
    fn render<'w>(
        item: &P,
        _view: (),
        _item_query: Option<()>,
        (mesh2d_bind_group, occluder_instances, mesh_allocator, metadata_fallback_buffer): SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let mesh2d_bind_group = mesh2d_bind_group.into_inner();
        let occluder_instances = occluder_instances.into_inner();
        let mesh_allocator = mesh_allocator.into_inner();
        let metadata_fallback_buffer = metadata_fallback_buffer.into_inner();

        let Some(occluder_instance) = occluder_instances.get(&item.main_entity()) else {
            return RenderCommandResult::Skip;
        };

        let metadata_slab_id = mesh_allocator
            .key_to_slab
            .get(&MeshAllocationKey::new(
                occluder_instance.mesh_asset_id,
                ElementClass::Metadata,
            ))
            .cloned()
            .unwrap_or(metadata_fallback_buffer.slab_id);

        let Some(bind_group) = mesh2d_bind_group.value.get(&metadata_slab_id) else {
            return RenderCommandResult::Failure(
                "The mesh2d bind group wasn't set in the render phase.",
            );
        };

        let mut dynamic_offsets: [u32; 1] = Default::default();
        let mut offset_count = 0;
        if let PhaseItemExtraIndex::DynamicOffset(dynamic_offset) = item.extra_index() {
            dynamic_offsets[offset_count] = dynamic_offset;
            offset_count += 1;
        }

        pass.set_bind_group(I, bind_group, &dynamic_offsets[..offset_count]);
        RenderCommandResult::Success
    }
}

pub struct SetMaskMaterialBindGroup<const I: usize>;
impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetMaskMaterialBindGroup<I> {
    type Param = (SRes<MaskMaterialBindGroups>, SRes<RenderOccluderInstances>);
    type ViewQuery = ();
    type ItemQuery = ();

    #[inline]
    fn render<'w>(
        item: &P,
        _view: (),
        _item_query: Option<()>,
        (bind_groups, occluder_instances): SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some(instance) = occluder_instances.into_inner().get(&item.main_entity()) else {
            return RenderCommandResult::Skip;
        };
        let Some(bind_group) = bind_groups.into_inner().get(&instance.alpha_mask) else {
            return RenderCommandResult::Skip;
        };
        pass.set_bind_group(I, bind_group, &[]);
        RenderCommandResult::Success
    }
}

pub struct DrawOccluderMesh;
impl<P: PhaseItem> RenderCommand<P> for DrawOccluderMesh {
    type Param = (
        SRes<RenderAssets<RenderMesh>>,
        SRes<RenderOccluderInstances>,
        SRes<MeshAllocator>,
    );
    type ViewQuery = ();
    type ItemQuery = ();

    #[inline]
    fn render<'w>(
        item: &P,
        _view: (),
        _item_query: Option<()>,
        (meshes, occluder_instances, mesh_allocator): SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let meshes = meshes.into_inner();
        let occluder_instances = occluder_instances.into_inner();
        let mesh_allocator = mesh_allocator.into_inner();

        let Some(occluder_instance) = occluder_instances.get(&item.main_entity()) else {
            return RenderCommandResult::Skip;
        };
        let Some(gpu_mesh) = meshes.get(occluder_instance.mesh_asset_id) else {
            return RenderCommandResult::Skip;
        };
        let Some(vertex_buffer_slice) =
            mesh_allocator.mesh_vertex_slice(&occluder_instance.mesh_asset_id)
        else {
            return RenderCommandResult::Skip;
        };

        pass.set_vertex_buffer(0, vertex_buffer_slice.buffer.slice(..));

        let batch_range = item.batch_range();
        match &gpu_mesh.buffer_info {
            RenderMeshBufferInfo::Indexed {
                index_format,
                count,
            } => {
                let Some(index_buffer_slice) =
                    mesh_allocator.mesh_index_slice(&occluder_instance.mesh_asset_id)
                else {
                    return RenderCommandResult::Skip;
                };

                pass.set_index_buffer(index_buffer_slice.buffer.slice(..), *index_format);
                pass.draw_indexed(
                    index_buffer_slice.range.start..(index_buffer_slice.range.start + count),
                    vertex_buffer_slice.range.start as i32,
                    batch_range.clone(),
                );
            }
            RenderMeshBufferInfo::NonIndexed => {
                pass.draw(vertex_buffer_slice.range, batch_range.clone());
            }
        }

        RenderCommandResult::Success
    }
}

#[derive(Resource)]
pub struct FloodPipeline {
    pub seed_layout: BindGroupLayoutDescriptor,
    pub seed_pipeline: CachedRenderPipelineId,
    pub layout: BindGroupLayoutDescriptor,
    pub pipeline: CachedRenderPipelineId,
}

pub fn init_flood_pipeline(
    mut commands: Commands,
    fullscreen_shader: Res<FullscreenShader>,
    pipeline_cache: Res<PipelineCache>,
    asset_server: Res<AssetServer>,
) {
    let seed_layout = BindGroupLayoutDescriptor::new(
        "flood_seed_bind_group_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
            ),
        ),
    );

    let fullscreen_vertex_state = fullscreen_shader.to_vertex_state();

    let seed_pipeline = pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
        label: Some("flood_seed_pipeline".into()),
        layout: vec![seed_layout.clone()],
        vertex: fullscreen_vertex_state.clone(),
        fragment: Some(FragmentState {
            shader: load_embedded_asset!(asset_server.as_ref(), "flood_seed.wesl"),
            shader_defs: vec![],
            entry_point: Some("fragment".into()),
            targets: vec![Some(ColorTargetState {
                format: TextureFormat::Rgba16Float,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
            constants: vec![],
        }),
        ..default()
    });

    let layout = BindGroupLayoutDescriptor::new(
        "flood_bind_group_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
                uniform_buffer::<UVec2>(true),
            ),
        ),
    );

    let pipeline = pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
        label: Some("flood_pipeline".into()),
        layout: vec![layout.clone()],
        vertex: fullscreen_vertex_state,
        fragment: Some(FragmentState {
            shader: load_embedded_asset!(asset_server.as_ref(), "flood.wesl"),
            shader_defs: vec![],
            entry_point: Some("fragment".into()),
            targets: vec![Some(ColorTargetState {
                format: TextureFormat::Rgba16Float,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
            constants: vec![],
        }),
        ..default()
    });

    commands.insert_resource(FloodPipeline {
        seed_pipeline,
        seed_layout,
        layout,
        pipeline,
    });
}

#[derive(Resource, Default)]
pub struct FloodStepUniforms {
    pub buffer: DynamicUniformBuffer<UVec2>,
    pub view_offsets: HashMap<RetainedViewEntity, Vec<u32>>,
}

pub fn prepare_flood_step_uniforms(
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    voronoi_textures: Res<VoronoiTextures>,
    mut flood_steps: ResMut<FloodStepUniforms>,
) {
    flood_steps.buffer.clear();
    flood_steps.view_offsets.clear();

    for (&retained_view, voronoi_tex) in voronoi_textures.iter() {
        let size = voronoi_tex.input().texture.size();
        let width = size.width.max(1);
        let height = size.height.max(1);
        let max_dim = width.max(height);

        let mut offsets = Vec::new();
        let mut step = max_dim / 2;

        while step >= 1 {
            let x_step = (step * width) / max_dim;
            let y_step = (step * height) / max_dim;
            offsets.push(
                flood_steps
                    .buffer
                    .push(&UVec2::new(x_step.max(1), y_step.max(1))),
            );
            step /= 2;
        }

        offsets.push(flood_steps.buffer.push(&UVec2::ONE));
        flood_steps.view_offsets.insert(retained_view, offsets);
    }

    flood_steps
        .buffer
        .write_buffer(&render_device, &render_queue);
}
