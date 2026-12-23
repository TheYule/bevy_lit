mod light2d_node;
mod post_process_node;
mod voronoi_node;

use std::ops::Range;

use indexmap::IndexMap;

use bevy::{
    core_pipeline::{
        Core2d, Core2dSystems, core_2d::extract_core_2d_camera_phases, tonemapping::tonemapping,
    },
    material::descriptor::BindGroupLayoutDescriptor,
    math::FloatOrd,
    platform::collections::{HashMap, HashSet},
    prelude::*,
    render::{
        Extract, Render, RenderApp, RenderStartup, RenderSystems,
        render_phase::{
            CachedRenderPipelinePhaseItem, DrawFunctionId, DrawFunctions, PhaseItem,
            PhaseItemExtraIndex, SortedPhaseItem, ViewSortedRenderPhases,
        },
        render_resource::{
            BindGroup, BindGroupEntries, BindGroupLayoutEntries, CachedRenderPipelineId, Extent3d,
            PipelineCache, Sampler, SamplerBindingType, ShaderStages, TextureDescriptor,
            TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
            binding_types::{sampler, texture_2d, uniform_buffer},
        },
        renderer::RenderDevice,
        sync_world::MainEntity,
        texture::{CachedTexture, TextureCache},
        uniform::ComponentUniforms,
        view::{ExtractedView, RetainedViewEntity, ViewTarget, ViewUniform, ViewUniforms},
    },
};

use crate::{
    post_process::render::ExtractedLighting2dSettings,
    render::{
        light2d_node::light2d_render_system, post_process_node::post_process_render_system,
        voronoi_node::voronoi_render_system,
    },
    settings::Lighting2dSettings,
};

pub struct Light2dRenderPlugin;
impl Plugin for Light2dRenderPlugin {
    fn build(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };

        render_app
            .init_resource::<VoronoiTextures>()
            .init_resource::<LightingTextures>()
            .init_resource::<ViewSortedRenderPhases<VoronoiPhase>>()
            .init_resource::<ViewSortedRenderPhases<Light2dPhase>>()
            .init_resource::<DrawFunctions<VoronoiPhase>>()
            .init_resource::<DrawFunctions<Light2dPhase>>()
            .add_systems(
                ExtractSchedule,
                extract_light2d_phases.after(extract_core_2d_camera_phases),
            )
            .add_systems(RenderStartup, init_lighting2d_render_resources)
            .add_systems(
                Render,
                (
                    prepare_lighting_textures.in_set(RenderSystems::PrepareResources),
                    prepare_light2d_view_bind_groups.in_set(RenderSystems::PrepareBindGroups),
                ),
            )
            .add_systems(
                Core2d,
                (
                    voronoi_render_system.in_set(Core2dSystems::Prepass),
                    light2d_render_system
                        .in_set(Core2dSystems::Prepass)
                        .after(voronoi_render_system),
                    post_process_render_system
                        .in_set(Core2dSystems::PostProcess)
                        .before(tonemapping),
                ),
            );
    }
}

#[derive(Resource)]
pub struct Lighting2dRenderResources {
    pub sampler: Sampler,
    pub light2d_view_layout: BindGroupLayoutDescriptor,
}

#[derive(Component, Deref, DerefMut)]
pub struct Light2dViewBindGroup(pub BindGroup);

pub fn init_lighting2d_render_resources(mut commands: Commands, render_device: Res<RenderDevice>) {
    let light2d_view_layout = BindGroupLayoutDescriptor::new(
        "light2d_view_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::VERTEX_FRAGMENT,
            (
                uniform_buffer::<ViewUniform>(true),
                uniform_buffer::<ExtractedLighting2dSettings>(true)
                    .visibility(ShaderStages::FRAGMENT),
                texture_2d(TextureSampleType::Float { filterable: true })
                    .visibility(ShaderStages::FRAGMENT),
                sampler(SamplerBindingType::Filtering).visibility(ShaderStages::FRAGMENT),
            ),
        ),
    );

    let sampler = render_device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("lighting2d_nearest_sampler"),
        ..default()
    });

    commands.insert_resource(Lighting2dRenderResources {
        sampler,
        light2d_view_layout,
    });
}

pub fn prepare_light2d_view_bind_groups(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    render_resources: Res<Lighting2dRenderResources>,
    view_uniforms: Res<ViewUniforms>,
    pipeline_cache: Res<PipelineCache>,
    voronoi_textures: Res<VoronoiTextures>,
    lighting2d_settings: Res<ComponentUniforms<ExtractedLighting2dSettings>>,
    views: Query<(Entity, &ExtractedView)>,
) {
    let (Some(view_binding), Some(lighting_settings_binding)) = (
        view_uniforms.uniforms.binding(),
        lighting2d_settings.binding(),
    ) else {
        return;
    };

    let layout = pipeline_cache.get_bind_group_layout(&render_resources.light2d_view_layout);

    for (entity, view) in &views {
        let Some(voronoi_texture) = voronoi_textures.get(&view.retained_view_entity) else {
            continue;
        };

        let view_bind_group = render_device.create_bind_group(
            "light2d_view_bind_group",
            &layout,
            &BindGroupEntries::sequential((
                view_binding.clone(),
                lighting_settings_binding.clone(),
                &voronoi_texture.input().default_view,
                &render_resources.sampler,
            )),
        );

        commands
            .entity(entity)
            .insert(Light2dViewBindGroup(view_bind_group));
    }
}

pub struct VoronoiPhase {
    pub sort_key: FloatOrd,
    pub pipeline: CachedRenderPipelineId,
    pub draw_function: DrawFunctionId,
    pub entity: (Entity, MainEntity),
    pub batch_range: Range<u32>,
    pub extra_index: PhaseItemExtraIndex,
    pub indexed: bool,
}

impl PhaseItem for VoronoiPhase {
    #[inline]
    fn entity(&self) -> Entity {
        self.entity.0
    }

    #[inline]
    fn main_entity(&self) -> MainEntity {
        self.entity.1
    }

    #[inline]
    fn draw_function(&self) -> DrawFunctionId {
        self.draw_function
    }

    #[inline]
    fn batch_range(&self) -> &Range<u32> {
        &self.batch_range
    }

    #[inline]
    fn batch_range_mut(&mut self) -> &mut Range<u32> {
        &mut self.batch_range
    }

    #[inline]
    fn extra_index(&self) -> PhaseItemExtraIndex {
        self.extra_index.clone()
    }

    #[inline]
    fn batch_range_and_extra_index_mut(&mut self) -> (&mut Range<u32>, &mut PhaseItemExtraIndex) {
        (&mut self.batch_range, &mut self.extra_index)
    }
}

impl SortedPhaseItem for VoronoiPhase {
    type SortKey = FloatOrd;

    #[inline]
    fn sort_key(&self) -> Self::SortKey {
        self.sort_key
    }

    fn recalculate_sort_keys(
        _items: &mut IndexMap<(Entity, MainEntity), Self, bevy::ecs::entity::EntityHash>,
        _view: &ExtractedView,
    ) {
    }

    fn indexed(&self) -> bool {
        self.indexed
    }
}

impl CachedRenderPipelinePhaseItem for VoronoiPhase {
    #[inline]
    fn cached_pipeline(&self) -> CachedRenderPipelineId {
        self.pipeline
    }
}

pub struct Light2dPhase {
    pub sort_key: FloatOrd,
    pub pipeline: CachedRenderPipelineId,
    pub draw_function: DrawFunctionId,
    pub entity: (Entity, MainEntity),
    pub batch_range: Range<u32>,
    pub extra_index: PhaseItemExtraIndex,
    pub indexed: bool,
}

impl PhaseItem for Light2dPhase {
    #[inline]
    fn entity(&self) -> Entity {
        self.entity.0
    }

    #[inline]
    fn main_entity(&self) -> MainEntity {
        self.entity.1
    }

    #[inline]
    fn draw_function(&self) -> DrawFunctionId {
        self.draw_function
    }

    #[inline]
    fn batch_range(&self) -> &Range<u32> {
        &self.batch_range
    }

    #[inline]
    fn batch_range_mut(&mut self) -> &mut Range<u32> {
        &mut self.batch_range
    }

    #[inline]
    fn extra_index(&self) -> PhaseItemExtraIndex {
        self.extra_index.clone()
    }

    #[inline]
    fn batch_range_and_extra_index_mut(&mut self) -> (&mut Range<u32>, &mut PhaseItemExtraIndex) {
        (&mut self.batch_range, &mut self.extra_index)
    }
}

impl SortedPhaseItem for Light2dPhase {
    type SortKey = FloatOrd;

    #[inline]
    fn sort_key(&self) -> Self::SortKey {
        self.sort_key
    }

    fn recalculate_sort_keys(
        _items: &mut IndexMap<(Entity, MainEntity), Self, bevy::ecs::entity::EntityHash>,
        _view: &ExtractedView,
    ) {
    }

    #[inline]
    fn indexed(&self) -> bool {
        self.indexed
    }
}

impl CachedRenderPipelinePhaseItem for Light2dPhase {
    #[inline]
    fn cached_pipeline(&self) -> CachedRenderPipelineId {
        self.pipeline
    }
}

pub fn extract_light2d_phases(
    cameras: Extract<Query<(Entity, &Camera), (With<Camera2d>, With<Lighting2dSettings>)>>,
    mut mask_phases: ResMut<ViewSortedRenderPhases<VoronoiPhase>>,
    mut light2d_phases: ResMut<ViewSortedRenderPhases<Light2dPhase>>,
    mut live_entities: Local<HashSet<RetainedViewEntity>>,
) {
    live_entities.clear();

    for (entity, camera) in &cameras {
        if !camera.is_active {
            continue;
        }

        let retained_view_entity = RetainedViewEntity::new(entity.into(), None, 0);

        mask_phases.prepare_for_new_frame(retained_view_entity);
        light2d_phases.prepare_for_new_frame(retained_view_entity);
        live_entities.insert(retained_view_entity);
    }

    // Clear out all dead views
    mask_phases.retain(|camera_entity, _| live_entities.contains(camera_entity));
    light2d_phases.retain(|camera_entity, _| live_entities.contains(camera_entity));
}

#[derive(Clone)]
pub struct FlipTexture {
    flip: bool,
    texture_a: CachedTexture,
    texture_b: CachedTexture,
}

impl FlipTexture {
    pub fn input(&self) -> &CachedTexture {
        if self.flip {
            &self.texture_b
        } else {
            &self.texture_a
        }
    }

    pub fn output(&self) -> &CachedTexture {
        if self.flip {
            &self.texture_a
        } else {
            &self.texture_b
        }
    }

    pub fn flip(&mut self) {
        self.flip = !self.flip;
    }

    pub fn is_flipped(&self) -> bool {
        self.flip
    }

    pub fn texture_a(&self) -> &CachedTexture {
        &self.texture_a
    }

    pub fn texture_b(&self) -> &CachedTexture {
        &self.texture_b
    }
}

#[derive(Resource, Deref, DerefMut, Default)]
pub struct LightingTextures(pub HashMap<RetainedViewEntity, FlipTexture>);

#[derive(Resource, Deref, DerefMut, Default)]
pub struct VoronoiTextures(pub HashMap<RetainedViewEntity, FlipTexture>);

pub fn prepare_lighting_textures(
    views: Query<(&ViewTarget, &ExtractedView, &ExtractedLighting2dSettings)>,
    render_device: Res<RenderDevice>,
    mut texture_cache: ResMut<TextureCache>,
    mut voronoi_textures: ResMut<VoronoiTextures>,
    mut lighting_textures: ResMut<LightingTextures>,
    mut live_entities: Local<HashSet<RetainedViewEntity>>,
) {
    live_entities.clear();

    for (view_target, extracted_view, settings) in &views {
        live_entities.insert(extracted_view.retained_view_entity);

        let size = view_target.main_texture().size();
        let size = Extent3d {
            width: ((size.width as f32 * settings.scale) as u32).max(1),
            height: ((size.height as f32 * settings.scale) as u32).max(1),
            depth_or_array_layers: size.depth_or_array_layers,
        };

        let descriptor = TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        };

        let mut tex = |label: &'static str| {
            texture_cache.get(
                &render_device,
                TextureDescriptor {
                    label: Some(label),
                    ..descriptor
                },
            )
        };

        voronoi_textures.insert(
            extracted_view.retained_view_entity,
            FlipTexture {
                flip: false,
                texture_a: tex("voronoi_texture_a"),
                texture_b: tex("voronoi_texture_b"),
            },
        );

        lighting_textures.insert(
            extracted_view.retained_view_entity,
            FlipTexture {
                flip: false,
                texture_a: tex("lighting_texture_a"),
                texture_b: tex("lighting_texture_b"),
            },
        );
    }

    voronoi_textures.retain(|entity, _| live_entities.contains(entity));
    lighting_textures.retain(|entity, _| live_entities.contains(entity));
}
