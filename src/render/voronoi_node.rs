use bevy::{
    ecs::world::World,
    prelude::*,
    render::{
        camera::ExtractedCamera,
        render_phase::{SortedRenderPhase, ViewSortedRenderPhases},
        render_resource::{
            BindGroup, BindGroupEntries, Operations, PipelineCache, RenderPassColorAttachment,
            RenderPassDescriptor, RenderPipeline,
        },
        renderer::{RenderContext, ViewQuery},
        view::ExtractedView,
    },
};
use wgpu::{LoadOp, StoreOp};

use crate::{
    render::{FlipTexture, Lighting2dRenderResources, VoronoiPhase, VoronoiTextures},
    voronoi::{FloodPipeline, FloodStepUniforms},
};

fn clear_voronoi_texture(ctx: &mut RenderContext, voronoi_texture: &FlipTexture) {
    let _pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("voronoi_clear_pass"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: &voronoi_texture.input().default_view,
            resolve_target: None,
            ops: Operations {
                load: LoadOp::Clear(LinearRgba::new(-1.0, -1.0, 0.0, 0.0).into()),
                store: StoreOp::Store,
            },
            depth_slice: None,
        })],
        ..default()
    });
}

pub fn run_mask_pass(
    world: &World,
    render_context: &mut RenderContext,
    phase: &SortedRenderPhase<VoronoiPhase>,
    view_entity: &Entity,
    voronoi_texture: &mut FlipTexture,
) {
    let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("mask_pass"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: &voronoi_texture.output().default_view,
            resolve_target: None,
            ops: Operations::default(),
            depth_slice: None,
        })],
        ..default()
    });

    if let Err(err) = phase.render(&mut pass, world, *view_entity) {
        error!("Error encountered while rendering the voronoi mask phase {err:?}");
    }

    voronoi_texture.flip();
}

pub fn run_flood_seed_pass(
    render_context: &mut RenderContext,
    pipeline: &RenderPipeline,
    bind_group: &BindGroup,
    voronoi_texture: &mut FlipTexture,
) {
    let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("flood_seed_pass"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: &voronoi_texture.output().default_view,
            resolve_target: None,
            ops: Operations::default(),
            depth_slice: None,
        })],
        ..default()
    });

    pass.set_render_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..3, 0..1);

    voronoi_texture.flip();
}

pub fn run_flood_pass(
    render_context: &mut RenderContext,
    pipeline: &RenderPipeline,
    bind_group: &BindGroup,
    step_offset: u32,
    voronoi_texture: &mut FlipTexture,
) {
    let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("flood_pass"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: &voronoi_texture.output().default_view,
            resolve_target: None,
            ops: Operations::default(),
            depth_slice: None,
        })],
        ..default()
    });

    pass.set_render_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[step_offset]);
    pass.draw(0..3, 0..1);

    voronoi_texture.flip();
}

pub fn voronoi_render_system(
    world: &World,
    view: ViewQuery<(&ExtractedCamera, &ExtractedView)>,
    mask_phases: Res<ViewSortedRenderPhases<VoronoiPhase>>,
    mut ctx: RenderContext,
) {
    let view_entity = view.entity();
    let (_camera, view) = view.into_inner();

    let Some(mask_phase) = mask_phases.get(&view.retained_view_entity) else {
        return;
    };

    let Some(mut voronoi_texture) = world
        .resource::<VoronoiTextures>()
        .get(&view.retained_view_entity)
        .cloned()
    else {
        return;
    };

    if mask_phase.items.is_empty() {
        clear_voronoi_texture(&mut ctx, &voronoi_texture);
        return;
    }

    let flood_pipeline = world.resource::<FloodPipeline>();
    let pipeline_cache = world.resource::<PipelineCache>();
    let flood_steps = world.resource::<FloodStepUniforms>();

    let (Some(seed_pipeline), Some(jfa_pipeline), Some(step_binding), Some(step_offsets)) = (
        pipeline_cache.get_render_pipeline(flood_pipeline.seed_pipeline),
        pipeline_cache.get_render_pipeline(flood_pipeline.pipeline),
        flood_steps.buffer.binding(),
        flood_steps.view_offsets.get(&view.retained_view_entity),
    ) else {
        clear_voronoi_texture(&mut ctx, &voronoi_texture);
        return;
    };

    let total_passes = 2 + step_offsets.len();
    if total_passes % 2 == 1 {
        voronoi_texture.flip();
    }

    run_mask_pass(
        world,
        &mut ctx,
        mask_phase,
        &view_entity,
        &mut voronoi_texture,
    );

    let sampler = &world
        .resource::<Lighting2dRenderResources>()
        .sampler;

    let seed_bind_group = ctx.render_device().create_bind_group(
        "flood_seed_bind_group",
        &pipeline_cache.get_bind_group_layout(&flood_pipeline.seed_layout),
        &BindGroupEntries::sequential((&voronoi_texture.input().default_view, sampler)),
    );
    run_flood_seed_pass(
        &mut ctx,
        seed_pipeline,
        &seed_bind_group,
        &mut voronoi_texture,
    );

    let flood_layout = pipeline_cache.get_bind_group_layout(&flood_pipeline.layout);
    let flood_bind_group_a = ctx.render_device().create_bind_group(
        "flood_bind_group_a",
        &flood_layout,
        &BindGroupEntries::sequential((
            &voronoi_texture.texture_a().default_view,
            sampler,
            step_binding.clone(),
        )),
    );
    let flood_bind_group_b = ctx.render_device().create_bind_group(
        "flood_bind_group_b",
        &flood_layout,
        &BindGroupEntries::sequential((
            &voronoi_texture.texture_b().default_view,
            sampler,
            step_binding,
        )),
    );

    for &step_offset in step_offsets {
        let bind_group = if voronoi_texture.is_flipped() {
            &flood_bind_group_b
        } else {
            &flood_bind_group_a
        };
        run_flood_pass(
            &mut ctx,
            jfa_pipeline,
            bind_group,
            step_offset,
            &mut voronoi_texture,
        );
    }

    debug_assert!(
        !voronoi_texture.is_flipped(),
        "Voronoi passes must finish with result in texture_a"
    );
}
