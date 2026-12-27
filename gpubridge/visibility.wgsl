// One byte per voxel counts unblocked samples from a 17 x 15 sky window.
// Each group integrates four adjacent voxels. Lane outputs occupy disjoint bytes
// between sets of 16 lanes. No sum exceeds 255 in any byte.
@group(0) @binding(0) var<storage, read> blocks: array<u32>;
@group(0) @binding(1) var<storage, read> jobs: array<u32>;
@group(0) @binding(4) var<storage, read_write> packed: array<u32>;
var<workgroup> votes: array<u32, 64>;

fn opaque(i: u32) -> bool {
    let m = (blocks[i >> 2u] >> ((i & 3u) * 8u)) & 255u;
    return m != 0u && m != 4u;
}

fn clear_ray(x: i32, y: i32, z: i32, ray: u32, w: u32) -> u32 {
    let dx = i32(ray % 17u) - 8;
    let dz = i32(ray / 17u) - 7;
    let edge = i32(16u * w);
    for (var h = 1; h <= 14 && y+h < 32; h++) {
        let a = x + ((h*dx+4) >> 3u);
        let b = z + ((h*dz+4) >> 3u);
        if (min(a,b) < 0 || max(a,b) >= edge) { break; }
        let col = u32(b / 16) * w + u32(a / 16);
        let i = col * 8192u + u32(y+h)*256u + (u32(b)&15u)*16u + (u32(a)&15u);
        if (opaque(i)) { return 0u; }
    }
    return 1u;
}

@compute @workgroup_size(64)
fn visibility(@builtin(workgroup_id) g: vec3<u32>,
              @builtin(local_invocation_index) lane: u32) {
    let w = jobs[0];
    let col = jobs[4u+g.y];
    let byte = lane / 16u;
    let cell = 4u*g.x + byte;
    let x = i32((col%w)*16u + (cell&15u));
    let z = i32((col/w)*16u + ((cell>>4u)&15u));
    let y = i32(cell>>8u);
    var total = 0u;
    if (!opaque(col*8192u + cell)) {
        for (var ray = lane%16u; ray < 255u; ray += 16u) {
            total += clear_ray(x, y, z, ray, w);
        }
    }
    votes[lane] = total << (8u*byte);
    workgroupBarrier();
    for (var step=32u; step>0u; step=step>>1u) {
        if (lane < step) { votes[lane] += votes[lane+step]; }
        workgroupBarrier();
    }
    if (lane == 0u) { packed[g.y*2048u + g.x] = votes[0]; }
}
