// One uint8 material and one packed light byte per voxel, in column order.
// Cells are addressed as column * 8192 + y * 256 + z * 16 + x.
@group(0) @binding(0) var<storage, read> blocks: array<u32>;
@group(0) @binding(1) var<storage, read> jobs: array<u32>;
@group(0) @binding(2) var<storage, read_write> light: array<u32>;
@group(0) @binding(3) var<storage, read_write> next_light: array<u32>;
@group(0) @binding(4) var<storage, read_write> packed: array<u32>;

fn material(i: u32) -> u32 {
    return (blocks[i >> 2u] >> ((i & 3u) * 8u)) & 255u;
}

fn read_light(i: u32) -> vec2<u32> {
    let v = light[i];
    return vec2<u32>(v & 15u, v >> 4u);
}

fn present(column: u32) -> bool {
    return jobs[4u + jobs[1] + column] != 0u;
}

@compute @workgroup_size(64)
fn seed_light(@builtin(global_invocation_id) id: vec3<u32>) {
    let base = jobs[4u + id.y] * 8192u + id.x;
    var sky = 15u;
    for (var y = 31; y >= 0; y--) {
        let i = base + u32(y) * 256u;
        let m = material(i);
        if (m == 1u || m == 3u) { sky = 0u; }
        if (m == 2u && sky > 0u) { sky--; }
        let source = select(select(0u, 14u, m == 4u), 15u, m == 3u);
        light[i] = sky | (source << 4u);
    }
}

@compute @workgroup_size(64)
fn spread(@builtin(global_invocation_id) id: vec3<u32>) {
    let col = jobs[4u + id.y];
    let i = col * 8192u + id.x;
    let m = material(i);
    if (m == 1u || m == 3u) {
        next_light[i] = light[i];
        return;
    }
    let w = jobs[0];
    let x = id.x & 15u;
    let z = (id.x >> 4u) & 15u;
    let y = id.x >> 8u;
    var adjacent = vec2<u32>(0u);
    if (y != 0u) { adjacent = max(adjacent, read_light(i-256u)); }
    if (y != 31u) { adjacent = max(adjacent, read_light(i+256u)); }
    if (x != 0u) { adjacent = max(adjacent, read_light(i-1u)); }
    else if (col % w != 0u && present(col-1u)) {
        adjacent = max(adjacent, read_light(i-8192u+15u));
    }
    if (x != 15u) { adjacent = max(adjacent, read_light(i+1u)); }
    else if (col % w != w-1u && present(col+1u)) {
        adjacent = max(adjacent, read_light(i+8192u-15u));
    }
    if (z != 0u) { adjacent = max(adjacent, read_light(i-16u)); }
    else if (col >= w && present(col-w)) {
        adjacent = max(adjacent, read_light(i-w*8192u+240u));
    }
    if (z != 15u) { adjacent = max(adjacent, read_light(i+16u)); }
    else if (col+w < w*w && present(col+w)) {
        adjacent = max(adjacent, read_light(i+w*8192u-240u));
    }
    let best = max(read_light(i), max(adjacent, vec2<u32>(1u)) - vec2<u32>(1u));
    next_light[i] = best.x | (best.y << 4u);
}

@compute @workgroup_size(64)
fn pack_light(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = jobs[4u + id.y] * 8192u + id.x * 4u;
    packed[id.y * 2048u + id.x] = light[i] | (light[i+1u] << 8u)
        | (light[i+2u] << 16u) | (light[i+3u] << 24u);
}
