use glam::*;
use rodio::{Decoder, OutputStream, Source};
use std::{collections::HashSet, fs::File, io::BufReader, sync::Arc, time::{Instant, SystemTime, UNIX_EPOCH}};
use wgpu::util::DeviceExt;
use winit::{
    event::*,
    event_loop::EventLoop,
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, WindowBuilder},
};

// ---------- mesh ----------
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct V { p: [f32; 3], n: [f32; 3], c: [f32; 3] }
const ATTRS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3];

#[derive(Default)]
struct Mesh { v: Vec<V>, i: Vec<u32> }
impl Mesh {
    fn face(&mut self, ctr: Vec3, half: Vec3, axis: usize, sign: f32, col: Vec3) {
        let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
        let (mut n, mut eb, mut ec) = (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
        n[axis] = sign; eb[b] = half[b]; ec[c] = half[c];
        let o = ctr + n * half;
        let s = self.v.len() as u32;
        for p in [o - eb - ec, o + eb - ec, o + eb + ec, o - eb + ec] {
            self.v.push(V { p: p.to_array(), n: n.to_array(), c: col.to_array() });
        }
        self.i.extend([s, s + 1, s + 2, s, s + 2, s + 3]);
    }
    fn bx(&mut self, lo: Vec3, hi: Vec3, col: Vec3) {
        let (c, h) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
        for a in 0..3 { for s in [-1.0, 1.0] { self.face(c, h, a, s, col); } }
    }
}

// ---------- rng ----------
struct Rng(u64);
impl Rng {
    fn u(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    fn f(&mut self, a: f32, b: f32) -> f32 { a + (b - a) * ((self.u() >> 40) as f32 / 16777216.0) }
}

// ---------- cave: horizontal tunnel along +X, carved from a solid voxel block ----------
const NX: usize = 140; const NY: usize = 22; const NZ: usize = 22; const CS: f32 = 5.0;
struct Cave { s: Vec<bool> }
fn idx(x: usize, y: usize, z: usize) -> usize { (x * NY + y) * NZ + z }
impl Cave {
    fn gen(seed: u64) -> Self {
        let mut r = Rng(seed | 1);
        for _ in 0..8 { r.u(); }
        let mut s = vec![true; NX * NY * NZ];
        let (mut cy, mut cz) = (NY as f32 / 2.0, NZ as f32 / 2.0);
        let (mut vy, mut vz) = (0.0f32, 0.0f32);
        let mut chamber = 0usize;
        for x in 1..NX - 1 {
            // random "chambers" widen the tunnel now and then
            if chamber == 0 && x > 12 && r.f(0.0, 1.0) < 0.04 { chamber = r.f(4.0, 10.0) as usize; }
            let rad = if x < 10 { 5.5 } else if chamber > 0 { chamber -= 1; r.f(4.6, 6.0) } else { r.f(2.7, 4.2) };
            vy = (vy + r.f(-0.3, 0.3)).clamp(-0.7, 0.7);
            vz = (vz + r.f(-0.3, 0.3)).clamp(-0.7, 0.7);
            cy = (cy + vy).clamp(rad + 1.0, NY as f32 - rad - 1.0);
            cz = (cz + vz).clamp(rad + 1.0, NZ as f32 - rad - 1.0);
            for y in 0..NY { for z in 0..NZ {
                let (dy, dz) = (y as f32 + 0.5 - cy, z as f32 + 0.5 - cz);
                if (dy * dy + dz * dz).sqrt() < rad { s[idx(x, y, z)] = false; }
            } }
        }
        Cave { s }
    }
    fn solid(&self, p: Vec3) -> bool {
        let c = (p / CS).floor();
        if c.x < 0.0 || c.y < 0.0 || c.z < 0.0 || c.x >= NX as f32 || c.y >= NY as f32 || c.z >= NZ as f32 { return true; }
        self.s[idx(c.x as usize, c.y as usize, c.z as usize)]
    }
    fn mesh(&self) -> Mesh {
        let mut m = Mesh::default();
        for x in 0..NX { for y in 0..NY { for z in 0..NZ {
            if !self.s[idx(x, y, z)] { continue; }
            for (a, sg) in [(0, -1i32), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)] {
                let mut c = [x as i32, y as i32, z as i32];
                c[a] += sg;
                if c[0] < 0 || c[1] < 0 || c[2] < 0 || c[0] >= NX as i32 || c[1] >= NY as i32 || c[2] >= NZ as i32 { continue; }
                if self.s[idx(c[0] as usize, c[1] as usize, c[2] as usize)] { continue; }
                let h = ((x * 7 + y * 13 + z * 29) % 5) as f32 * 0.03;
                let col = if a == 1 && sg > 0 { vec3(0.22, 0.2, 0.18) } else { vec3(0.3, 0.27, 0.25) } + Vec3::splat(h);
                m.face((vec3(x as f32, y as f32, z as f32) + 0.5) * CS, Vec3::splat(CS * 0.5), a, sg as f32, col);
            }
        } } }
        m
    }
}

// ---------- test submarine (local space: floor y=0, nose toward -Z) ----------
fn sub_mesh() -> Mesh {
    let mut m = Mesh::default();
    let (hull, dark, red, wood, lamp) = (vec3(0.45, 0.48, 0.5), vec3(0.25, 0.27, 0.3), vec3(0.6, 0.15, 0.1), vec3(0.5, 0.35, 0.2), vec3(1.0, 0.9, 0.5));
    m.bx(vec3(-2.2, -0.2, -4.2), vec3(2.2, 0.0, 4.2), dark);   // floor
    m.bx(vec3(-2.2, 2.6, -4.2), vec3(2.2, 2.8, 4.2), hull);    // ceiling
    m.bx(vec3(-2.2, 0.0, -4.2), vec3(-2.0, 2.6, 4.2), hull);   // left wall
    m.bx(vec3(2.0, 0.0, -4.2), vec3(2.2, 2.6, 4.2), hull);     // right wall
    m.bx(vec3(-2.0, 0.0, 4.0), vec3(2.0, 2.6, 4.2), hull);     // back wall
    m.bx(vec3(-2.0, 0.0, -4.2), vec3(2.0, 0.9, -4.0), hull);   // front, below window
    m.bx(vec3(-2.0, 2.0, -4.2), vec3(2.0, 2.6, -4.0), hull);   // front, above window
    m.bx(vec3(-2.0, 0.9, -4.2), vec3(-1.4, 2.0, -4.0), hull);  // window posts
    m.bx(vec3(1.4, 0.9, -4.2), vec3(2.0, 2.0, -4.0), hull);
    m.bx(vec3(-1.4, 0.0, -3.8), vec3(1.4, 1.0, -3.0), red);    // helm console
    m.bx(vec3(1.0, 0.0, 1.0), vec3(1.95, 0.5, 3.6), wood);     // bunk
    m.bx(vec3(-1.9, 0.0, 2.0), vec3(-1.2, 0.8, 3.0), wood);    // crate
    m.bx(vec3(-0.4, 2.5, -0.4), vec3(0.4, 2.6, 0.4), lamp);    // ceiling lamp
    m.bx(vec3(-0.2, 0.4, 4.2), vec3(0.2, 2.2, 5.0), dark);     // tail fin
    m
}

// ---------- gpu ----------
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uni { vp: [[f32; 4]; 4], m: [[f32; 4]; 4], cam: [f32; 4] }
struct Obj { vb: wgpu::Buffer, ib: wgpu::Buffer, n: u32, ub: wgpu::Buffer, bg: wgpu::BindGroup }
fn mk(d: &wgpu::Device, bgl: &wgpu::BindGroupLayout, m: &Mesh) -> Obj {
    let vb = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&m.v), usage: wgpu::BufferUsages::VERTEX });
    let ib = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&m.i), usage: wgpu::BufferUsages::INDEX });
    let ub = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: std::mem::size_of::<Uni>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: bgl, entries: &[wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() }] });
    Obj { vb, ib, n: m.i.len() as u32, ub, bg }
}
fn depth_view(d: &wgpu::Device, w: u32, h: u32) -> wgpu::TextureView {
    d.create_texture(&wgpu::TextureDescriptor {
        label: None, size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1,
        dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Depth32Float, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
    }).create_view(&Default::default())
}

const SHADER: &str = r#"
struct U { vp: mat4x4<f32>, m: mat4x4<f32>, cam: vec4<f32> };
@group(0) @binding(0) var<uniform> u: U;
struct O { @builtin(position) p: vec4<f32>, @location(0) c: vec3<f32>, @location(1) n: vec3<f32>, @location(2) w: vec3<f32> };
@vertex fn vs(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>, @location(2) c: vec3<f32>) -> O {
    let w = u.m * vec4<f32>(p, 1.0);
    var o: O; o.p = u.vp * w; o.c = c; o.n = (u.m * vec4<f32>(n, 0.0)).xyz; o.w = w.xyz; return o;
}
@fragment fn fs(i: O) -> @location(0) vec4<f32> {
    let l = max(dot(normalize(i.n), normalize(vec3<f32>(0.3, 0.8, 0.4))), 0.0) * 0.6 + 0.4;
    let f = 1.0 - exp(-distance(i.w, u.cam.xyz) * u.cam.w);
    return vec4<f32>(mix(i.c * l, vec3<f32>(0.005, 0.03, 0.05), f), 1.0);
}
"#;

// ---------- sub collision ----------
fn sub_ok(c: &Cave, p: Vec3, h: f32) -> bool {
    let m = Mat4::from_translation(p) * Mat4::from_rotation_y(h);
    for x in [-2.4, 0.0, 2.4] { for y in [-0.4, 1.3, 3.0] { for z in [-4.4, 0.0, 5.2] {
        if c.solid(m.transform_point3(vec3(x, y, z))) { return false; }
    } } }
    true
}
fn spawn() -> (Vec3, f32) { (vec3(6.5 * CS, NY as f32 / 2.0 * CS - 1.3, NZ as f32 / 2.0 * CS), -std::f32::consts::FRAC_PI_2) }
fn seed() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(12345) }

fn main() {
    let el = EventLoop::new().unwrap();
    let win = Arc::new(WindowBuilder::new().with_title("DeepSub | WASD+mouse: walk | arrows: drive | R/F: up/down | G: new cave").build(&el).unwrap());
    let _ = win.set_cursor_grab(CursorGrabMode::Locked).or_else(|_| win.set_cursor_grab(CursorGrabMode::Confined));
    win.set_cursor_visible(false);

    let inst = wgpu::Instance::default();
    let surf = inst.create_surface(win.clone()).unwrap();
    let ad = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions { compatible_surface: Some(&surf), ..Default::default() })).unwrap();
    let (dev, q) = pollster::block_on(ad.request_device(&wgpu::DeviceDescriptor::default(), None)).unwrap();
    let caps = surf.get_capabilities(&ad);
    let fmt = caps.formats.iter().copied().find(|f| f.is_srgb()).unwrap_or(caps.formats[0]);
    let sz = win.inner_size();
    let mut cfg = wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT, format: fmt, width: sz.width.max(1), height: sz.height.max(1),
        present_mode: wgpu::PresentMode::Fifo, desired_maximum_frame_latency: 2, alpha_mode: caps.alpha_modes[0], view_formats: vec![],
    };
    surf.configure(&dev, &cfg);
    let mut depth = depth_view(&dev, cfg.width, cfg.height);

    let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0, visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None,
        }],
    });
    let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&bgl], push_constant_ranges: &[] });
    let sh = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
    let pipe = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None, layout: Some(&pl),
        vertex: wgpu::VertexState { module: &sh, entry_point: "vs", buffers: &[wgpu::VertexBufferLayout { array_stride: 36, step_mode: wgpu::VertexStepMode::Vertex, attributes: &ATTRS }] },
        fragment: Some(wgpu::FragmentState { module: &sh, entry_point: "fs", targets: &[Some(fmt.into())] }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState { format: wgpu::TextureFormat::Depth32Float, depth_write_enabled: true, depth_compare: wgpu::CompareFunction::Less, stencil: Default::default(), bias: Default::default() }),
        multisample: wgpu::MultisampleState::default(), multiview: None,
    });

    let mut cave = Cave::gen(seed());
    let mut cave_o = mk(&dev, &bgl, &cave.mesh());
    let sub_o = mk(&dev, &bgl, &sub_mesh());
    let (mut pos, mut h) = spawn();
    let (mut speed, mut vy) = (0.0f32, 0.0f32);
    let (mut pp, mut ly, mut pitch) = (vec2(0.0, 1.0), 0.0f32, 0.0f32);
    let (mut foot, mut drip, mut step_n) = (0.0f32, 3.0f32, 0u32);
    let mut keys: HashSet<KeyCode> = HashSet::new();
    let mut last = Instant::now();

    let audio = OutputStream::try_default().ok();
    let play = move |name: String| {
        if let Some((_, hd)) = &audio {
            if let Ok(f) = File::open(format!("assets/audio/new/{name}.wav")) {
                if let Ok(d) = Decoder::new(BufReader::new(f)) { let _ = hd.play_raw(d.convert_samples::<f32>()); }
            }
        }
    };

    el.run(move |ev, elwt| match ev {
        Event::DeviceEvent { event: DeviceEvent::MouseMotion { delta }, .. } => {
            ly -= delta.0 as f32 * 0.0025;
            pitch = (pitch - delta.1 as f32 * 0.0025).clamp(-1.5, 1.5);
        }
        Event::AboutToWait => win.request_redraw(),
        Event::WindowEvent { event, .. } => match event {
            WindowEvent::CloseRequested => elwt.exit(),
            WindowEvent::Resized(s) => {
                cfg.width = s.width.max(1); cfg.height = s.height.max(1);
                surf.configure(&dev, &cfg);
                depth = depth_view(&dev, cfg.width, cfg.height);
            }
            WindowEvent::KeyboardInput { event: ke, .. } => {
                if let PhysicalKey::Code(c) = ke.physical_key {
                    if ke.state == ElementState::Pressed {
                        if c == KeyCode::Escape { elwt.exit(); }
                        if c == KeyCode::KeyG && !ke.repeat { // brand-new random cave
                            cave = Cave::gen(seed());
                            cave_o = mk(&dev, &bgl, &cave.mesh());
                            let s = spawn(); pos = s.0; h = s.1; speed = 0.0; vy = 0.0;
                        }
                        keys.insert(c);
                    } else { keys.remove(&c); }
                }
            }
            WindowEvent::RedrawRequested => {
                let dt = last.elapsed().as_secs_f32().min(0.05);
                last = Instant::now();
                let k = |c: KeyCode| keys.contains(&c) as i32 as f32;

                // walk inside the sub (first person)
                let (fw, st) = (k(KeyCode::KeyW) - k(KeyCode::KeyS), k(KeyCode::KeyD) - k(KeyCode::KeyA));
                let mv = vec2(-ly.sin() * fw + ly.cos() * st, -ly.cos() * fw - ly.sin() * st).normalize_or_zero();
                pp = (pp + mv * 3.0 * dt).clamp(vec2(-1.6, -2.7), vec2(1.6, 3.4));
                if mv != Vec2::ZERO {
                    foot -= dt;
                    if foot <= 0.0 { foot = 0.45; step_n = step_n % 6 + 1; play(format!("foot_walk_metal_{step_n}")); }
                } else { foot = 0.0; }
                drip -= dt;
                if drip <= 0.0 { drip = 4.0 + (seed() % 5000) as f32 / 1000.0; play(format!("drip_{}", seed() % 3 + 1)); }

                // drive the sub (test controls)
                let target = (k(KeyCode::ArrowUp) - k(KeyCode::ArrowDown)) * 8.0;
                speed += (target - speed) * (1.0 - (-dt * 0.8).exp());
                vy += ((k(KeyCode::KeyR) - k(KeyCode::KeyF)) * 4.0 - vy) * (1.0 - (-dt * 1.5).exp());
                let nh = h + (k(KeyCode::ArrowLeft) - k(KeyCode::ArrowRight)) * 0.5 * dt;
                if sub_ok(&cave, pos, nh) { h = nh; }
                let fwd = Quat::from_rotation_y(h) * Vec3::NEG_Z;
                for d in [fwd * speed * dt, Vec3::Y * vy * dt] {
                    let c = pos + d;
                    if sub_ok(&cave, c, h) { pos = c; } else { speed = 0.0; vy = 0.0; }
                }

                // camera at eye level, relative to the sub
                let model = Mat4::from_translation(pos) * Mat4::from_rotation_y(h);
                let camw = model * Mat4::from_translation(vec3(pp.x, 1.7, pp.y)) * Mat4::from_rotation_y(ly) * Mat4::from_rotation_x(pitch);
                let vp = Mat4::perspective_rh(1.2, cfg.width as f32 / cfg.height as f32, 0.05, 400.0) * camw.inverse();
                let cp = camw.w_axis.truncate();
                let cam = [cp.x, cp.y, cp.z, 0.03];
                q.write_buffer(&cave_o.ub, 0, bytemuck::bytes_of(&Uni { vp: vp.to_cols_array_2d(), m: Mat4::IDENTITY.to_cols_array_2d(), cam }));
                q.write_buffer(&sub_o.ub, 0, bytemuck::bytes_of(&Uni { vp: vp.to_cols_array_2d(), m: model.to_cols_array_2d(), cam }));

                let frame = match surf.get_current_texture() { Ok(f) => f, Err(_) => { surf.configure(&dev, &cfg); return; } };
                let view = frame.texture.create_view(&Default::default());
                let mut enc = dev.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: None,
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.005, g: 0.03, b: 0.05, a: 1.0 }), store: wgpu::StoreOp::Store } })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
                        timestamp_writes: None, occlusion_query_set: None,
                    });
                    pass.set_pipeline(&pipe);
                    for o in [&cave_o, &sub_o] {
                        pass.set_bind_group(0, &o.bg, &[]);
                        pass.set_vertex_buffer(0, o.vb.slice(..));
                        pass.set_index_buffer(o.ib.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..o.n, 0, 0..1);
                    }
                }
                q.submit([enc.finish()]);
                frame.present();
            }
            _ => {}
        },
        _ => {}
    }).unwrap();
}
