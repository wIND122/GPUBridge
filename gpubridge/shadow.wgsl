// Fixed-point visibility through a tiled pavilion under a square sky light.
// One workgroup per floor texel. The lanes share the rays, then reduce hits.
struct Job { first: u32, side: u32, rays: u32, seed: u32 }
@group(0) @binding(0) var<uniform> job: Job;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
var<workgroup> counts: array<u32, 64>;

fn mix32(value: u32) -> u32 {
    var x = value;
    x = (x ^ (x >> 16u)) * 0x7feb352du;
    x = (x ^ (x >> 15u)) * 0x846ca68bu;
    return x ^ (x >> 16u);
}

fn visible(origin: vec2<i32>, noise: u32) -> u32 {
    let dir = vec2<i32>(i32(noise & 127u) - 48, i32((noise >> 8u) & 127u) - 96);
    for (var z = 1; z <= 16; z++) {
        let p = ((origin + dir * z) >> vec2<u32>(4u)) & vec2<i32>(255);
        let d = abs(p - vec2<i32>(128));
        let outer = max(d.x, d.y);
        let inner = min(d.x, d.y);
        // Corner pillars, a projecting cornice, then a perforated canopy.
        if (inner > 109 - z / 3 || (z >= 11 && z <= 12 && outer > 115)
            || (z == 15 && outer < 87 && d.x * d.x + d.y * d.y > 44 * 44
                && (inner < 7 || abs(d.x - d.y) < 9 || outer > 76))) {
            return 0u;
        }
    }
    return 1u;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
    let id = group.x + job.first;
    let grid = vec2<u32>(id % job.side, id / job.side);
    let origin = vec2<i32>(((grid * 2u + 1u) * 6144u) / job.side + 4096u);
    let base = mix32(id ^ job.seed);
    var n = 0u;
    for (var ray = lane; ray < job.rays; ray += 64u) {
        n += visible(origin, mix32(base + ray));
    }
    counts[lane] = n;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride) { counts[lane] += counts[lane + stride]; }
        workgroupBarrier();
    }
    if (lane == 0u) { output[group.x] = counts[0]; }
}
