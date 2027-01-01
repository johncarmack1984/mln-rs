use mln_style::collections::VecMap;

use super::{MAX_MESHES, MeshKey, evict_meshes};

fn key(index: usize) -> MeshKey {
    (index as u8, false, false)
}

#[test]
fn eviction_keeps_the_frames_meshes_and_those_drawn_most_recently() {
    // (each mesh's last frame, the frame, the meshes kept by index)
    let over = MAX_MESHES + 4;
    let cases: [(Vec<u64>, u64, Vec<usize>); 3] = [
        ((1..=10).collect(), 10, (0..10).collect()),
        ((1..=over as u64).collect(), over as u64, (4..over).collect()),
        (vec![5; over], 5, (0..over).collect()),
    ];
    for (last_drawn, frame, kept) in cases {
        let mut meshes: VecMap<MeshKey, ((), u64)> =
            last_drawn.iter().enumerate().map(|(index, &last)| (key(index), ((), last))).collect();
        evict_meshes(&mut meshes, frame);
        let expected: Vec<MeshKey> = kept.into_iter().map(key).collect();
        assert_eq!(meshes.keys().copied().collect::<Vec<_>>(), expected, "last drawn {last_drawn:?}, frame {frame}");
    }
}
