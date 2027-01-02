// Lit 3D cubes that fall onto a floor, in a resizable window.
// Physics by goose_physics (Box3D). Space drops a new cube, arrow keys move
// the camera around; Escape or closing the window quits.
// Adapted from samples/27_gfx_cube.goose in aardappel/goose.

import std;
import vec;
import math;
import gfx;
import physics;

// Meters and seconds. The floor's top is at y = 0.
let CUBE_HALF = float3 { 0.5, 0.5, 0.5 };
let FLOOR_HALF = float3 { 5.0, 0.25, 5.0 };
let SPAWN_HEIGHT: f32 = 6.0;    // of a new cube's center
let STEP: f32 = 1.0 / 60.0;

// One corner of one face: where it is, which way the face points, and the
// face's color as four bytes, which the pipeline below has the shader read
// as a vec4 from 0 to 1.
struct Vertex { pos: float3, normal: float3, color: u8[4] }

// The vertex shader's uniform block: two column-major matrices. std140 lays
// those out with no padding, so the packed Goose struct matches it exactly.
struct Transform { model: gfx::mat4, view_proj: gfx::mat4 }

// Four corners and two triangles per face, counterclockwise seen from
// outside, which is what culling back faces keeps.
fn box(verts: Vertex[>..]&, indices: u16[>..]&, half: float3, colors: u8[4][6]) {
    let axes: float3[3] = [float3 { 1.0, 0.0, 0.0 }, float3 { 0.0, 1.0, 0.0 },
                           float3 { 0.0, 0.0, 1.0 }];
    for f in 6 {
        // A face's normal, and two directions along it whose cross product
        // is the normal.
        let sign: f32 = if f % 2 == 0 { 1.0 } else { -1.0 };
        let n = axes[f / 2] * float3 { sign, sign, sign };
        let u = axes[(f / 2 + 1) % 3] * float3 { sign, sign, sign };
        let v = cross(n, u);
        let base = verts.len as u16;
        let corners: float2[4] = [float2 { -1.0, -1.0 }, float2 { 1.0, -1.0 },
                                  float2 { 1.0, 1.0 }, float2 { -1.0, 1.0 }];
        for c in corners {
            let p = n + u * float3 { c.x, c.x, c.x } + v * float3 { c.y, c.y, c.y };
            verts.push(Vertex { pos: p * half, normal: n, color: colors[f] });
        }
        indices.append([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

// Where a body is, as a model matrix: its rotation, then its position.
fn model_matrix(t: physics::Transform) -> gfx::mat4 {
    let m = physics::rotation_matrix(t.q);
    gfx::mat4 { c0: float4 { m.cx.x, m.cx.y, m.cx.z, 0.0 },
                c1: float4 { m.cy.x, m.cy.y, m.cy.z, 0.0 },
                c2: float4 { m.cz.x, m.cz.y, m.cz.z, 0.0 },
                c3: float4 { t.p.x, t.p.y, t.p.z, 1.0 } }
}

fn main() {
    guard gfx::open("Goose Lab: falling cubes", 800, 600, gfx::WINDOW_RESIZABLE) else {
        print("gfx: ", gfx::error());
        return;
    }
    defer gfx::close();

    // Two boxes with the same indices, so one index buffer serves both.
    let cube_colors: u8[4][6] = [[230, 80, 60, 255], [240, 170, 50, 255], [90, 200, 90, 255],
                                 [70, 160, 230, 255], [160, 100, 220, 255], [230, 230, 230, 255]];
    let floor_color: u8[4] = [110, 118, 128, 255];
    let floor_colors: u8[4][6] = [floor_color, floor_color, floor_color,
                                  floor_color, floor_color, floor_color];
    var verts:   Vertex[>..] = [];
    var indices: u16[>..]    = [];
    box(verts, indices, CUBE_HALF, cube_colors);
    var floor_verts:   Vertex[>..] = [];
    var floor_indices: u16[>..]    = [];
    box(floor_verts, floor_indices, FLOOR_HALF, floor_colors);
    let cube_buffer = gfx::vertex_buffer(bytes_of(verts));
    let floor_buffer = gfx::vertex_buffer(bytes_of(floor_verts));
    let index_buffer = gfx::index_buffer(bytes_of(indices));
    // The vertex shader: each corner moved by the model and view-projection
    // matrices of a uniform block, its normal turned with the model.
    let cube_vs = embed_shader("vert", """
        layout(location = 0) in vec3 a_pos;
        layout(location = 1) in vec3 a_normal;
        layout(location = 2) in vec4 a_color;
        layout(set = 1, binding = 0) uniform Transform {
            mat4 model;
            mat4 view_proj;
        };
        layout(location = 0) out vec3 v_normal;
        layout(location = 1) out vec4 v_color;
        void main() {
            v_normal = (model * vec4(a_normal, 0.0)).xyz;
            v_color = a_color;
            gl_Position = view_proj * model * vec4(a_pos, 1.0);
        }
        """);
    // The fragment shader: the face color, lit from one direction, with some
    // light everywhere.
    let cube_fs = embed_shader("frag", """
        layout(location = 0) in vec3 v_normal;
        layout(location = 1) in vec4 v_color;
        layout(location = 0) out vec4 result;
        void main() {
            float light = max(dot(normalize(v_normal), normalize(vec3(0.4, 0.8, 0.6))), 0.0);
            result = vec4(v_color.rgb * (0.25 + 0.75 * light), 1.0);
        }
        """);
    // The vertex shader's inputs are read from a vertex buffer in order,
    // laid out as Vertex is; only the color needs saying, since it is bytes
    // and not floats.
    var desc = gfx::PipelineDesc { cull: gfx::CULL_BACK, depth_test: true, depth_write: true };
    desc.formats[2] = gfx::VERTEX_UBYTE4_NORM;
    let cube_pipeline = gfx::pipeline(cube_vs, cube_fs, desc);

    // The physics world, with gravity of -10 m/s^2 along y.
    let world = physics::create_world();
    defer physics::destroy(world);

    // The floor is a static body: it never moves.
    let floor_at = float3 { 0.0, -FLOOR_HALF.y, 0.0 };
    let ground = physics::create_body(world, physics::BodyDef { position: floor_at });
    physics::create_box_shape(ground, physics::ShapeDef {}, FLOOR_HALF);

    // One body per cube, added when Space is pressed.
    var cubes: physics::Body[>..] = [];

    var yaw:   f32 = 0.6;
    var pitch: f32 = 0.35;
    var pending: f64 = 0.0;     // time not yet simulated
    while gfx::frame() {
        if gfx::key_pressed("Escape") { break; }
        if gfx::key_down("Left")  { yaw -= 0.02; }
        if gfx::key_down("Right") { yaw += 0.02; }
        if gfx::key_down("Up")    { pitch = min(pitch + 0.02, 1.4); }
        if gfx::key_down("Down")  { pitch = max(pitch - 0.02, 0.05); }

        // A new dynamic cube, high up: gravity and collisions move it.
        if gfx::key_pressed("Space") {
            let body = physics::create_body(world, physics::BodyDef {
                body_type: physics::DYNAMIC, position: float3 { 0.0, SPAWN_HEIGHT, 0.0 } });
            physics::create_box_shape(body, physics::ShapeDef {}, CUBE_HALF);
            cubes.push(body);
        }

        // Fixed steps, so the fall takes as long on any display.
        pending += min(gfx::delta_time(), 0.1);
        while pending >= STEP {
            physics::step(world, STEP, 4);
            pending -= STEP;
        }

        // Read the size every frame, so the scene keeps its shape on resize.
        let size = gfx::screen_size();
        let aspect = size.x as f32 / size.y;
        let eye = float3 { 11.0 * cos(pitch) * sin(yaw), 2.0 + 11.0 * sin(pitch),
                           11.0 * cos(pitch) * cos(yaw) };
        let view = gfx::look_at(eye, float3 { 0.0, 2.0, 0.0 }, float3 { 0.0, 1.0, 0.0 });
        let projection = gfx::perspective(0.8, aspect, 0.1, 50.0);
        let view_proj = gfx::mul(projection, view);
        let floor_transform = physics::Transform { p: floor_at, q: physics::quat_identity };

        gfx::begin_screen(float4 { 0.1, 0.12, 0.16, 1.0 });
        gfx::bind(cube_pipeline);
        gfx::bind_index_buffer(index_buffer, 2);

        gfx::bind_vertex_buffer(floor_buffer);
        gfx::uniforms(gfx::VERTEX, 0, Transform { model: model_matrix(floor_transform),
                                                  view_proj: view_proj });
        gfx::draw_indexed(indices.len);

        gfx::bind_vertex_buffer(cube_buffer);
        for body in cubes {
            gfx::uniforms(gfx::VERTEX, 0, Transform { model: model_matrix(physics::transform(body)),
                                                      view_proj: view_proj });
            gfx::draw_indexed(indices.len);
        }
        gfx::end_pass();
    }
}
