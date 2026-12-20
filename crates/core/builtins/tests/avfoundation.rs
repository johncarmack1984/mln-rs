// The AVFoundation player (`platform_players` on Apple platforms), playing
// testdata/video/quarters-apple.mp4 through a FileSource. AVFoundation steps
// players on the main thread, so this test brings its own harness: each test
// runs on a thread while the main thread runs its run loop.

fn main() {
    #[cfg(target_vendor = "apple")]
    apple::main();
}

#[cfg(target_vendor = "apple")]
mod apple {
    #![expect(unsafe_code, reason = "CoreFoundation's run loop and CoreVideo's buffers")]

    use std::ffi::{c_int, c_void};
    use std::io::Write as _;
    use std::sync::{Arc, LazyLock, mpsc};
    use std::time::{Duration, Instant};

    use mln_builtins::sources::video::platform_players;
    use mln_engine::storage::{FileSource, Resource, Responder, Response};
    use mln_engine::video::{
        CpuPlane, FrameSink, FrameSlot, GpuFrame, Newest, OpenRequest, VideoFrame, VideoPixels, VideoPlayer, YuvColor,
        YuvRange,
    };
    use mln_gfx::Size;
    use objc2_core_video::{
        CVPixelBuffer, CVPixelBufferGetBaseAddressOfPlane, CVPixelBufferGetBytesPerRowOfPlane,
        CVPixelBufferGetHeightOfPlane, CVPixelBufferGetIOSurface, CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags,
        CVPixelBufferUnlockBaseAddress, kCVReturnSuccess,
    };
    use parking_lot::{Condvar, Mutex};

    /// A two-second, 10 fps, 128x96 H.264 video whose quarters are four
    /// colors for its first second, and the same colors in other places for
    /// its second.
    static QUARTERS: LazyLock<Vec<u8>> = LazyLock::new(|| {
        let manifest = std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR");
        let path = std::path::Path::new(&manifest).join("testdata/video/quarters-apple.mp4");
        std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
    });
    const SIZE: Size = Size { width: 128, height: 96 };
    const FIRST: [[u8; 3]; 4] = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [64, 128, 192]];
    const SECOND: [[u8; 3]; 4] = [FIRST[2], FIRST[0], FIRST[3], FIRST[1]];

    const TESTS: &[(&str, fn())] = &[
        (
            "frames_in_memory_arrive_with_the_videos_size_and_colors",
            frames_in_memory_arrive_with_the_videos_size_and_colors,
        ),
        ("frames_on_the_gpu_are_iosurface_backed_pixel_buffers", frames_on_the_gpu_are_iosurface_backed_pixel_buffers),
        ("a_paused_video_sends_the_frame_it_seeks_to", a_paused_video_sends_the_frame_it_seeks_to),
        ("a_refused_gpu_frame_comes_again_in_memory", a_refused_gpu_frame_comes_again_in_memory),
        ("the_video_loops", the_video_loops),
        ("a_file_that_isnt_a_video_fails", a_file_that_isnt_a_video_fails),
        ("the_first_url_that_plays_plays", the_first_url_that_plays_plays),
        (
            "dropping_a_player_releases_storage_and_cancels_pending_reads",
            dropping_a_player_releases_storage_and_cancels_pending_reads,
        ),
    ];

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        static kCFRunLoopDefaultMode: *const c_void;
        fn CFRunLoopRunInMode(mode: *const c_void, seconds: f64, return_after_source_handled: u8) -> i32;
    }

    unsafe extern "C" {
        fn pthread_main_np() -> c_int;
    }

    /// The test that needs the main thread to run no run loop.
    const WITHOUT_RUN_LOOP: &str = "a_main_thread_without_a_run_loop_fails_the_video";

    /// Parsed libtest / cargo-nextest CLI arguments for this custom harness.
    struct Args {
        list: bool,
        ignored: bool,
        exact: bool,
        json: bool,
        report_time: bool,
        filters: Vec<String>,
        skips: Vec<String>,
    }

    impl Args {
        fn parse() -> Self {
            let mut parsed = Self {
                list: false,
                ignored: false,
                exact: false,
                json: false,
                report_time: false,
                filters: Vec::new(),
                skips: Vec::new(),
            };
            let mut args = std::env::args().skip(1);
            let mut positional_only = false;
            while let Some(arg) = args.next() {
                if positional_only {
                    parsed.filters.push(arg);
                    continue;
                }
                match arg.as_str() {
                    "--" => positional_only = true,
                    "--list" => parsed.list = true,
                    "--ignored" => parsed.ignored = true,
                    "--exact" => parsed.exact = true,
                    "--report-time" => parsed.report_time = true,
                    "--format" => {
                        if let Some(format) = args.next() {
                            parsed.json = format == "json";
                        }
                    }
                    "--skip" => {
                        if let Some(skip) = args.next() {
                            parsed.skips.push(skip);
                        }
                    }
                    "--color" | "--test-threads" | "--logfile" | "--shuffle-seed" | "-Z" => {
                        let _ = args.next();
                    }
                    flag if flag.starts_with("--format=") => {
                        if let Some(format) = flag.strip_prefix("--format=") {
                            parsed.json = format == "json";
                        }
                    }
                    flag if flag.starts_with("--skip=") => {
                        if let Some(skip) = flag.strip_prefix("--skip=") {
                            parsed.skips.push(skip.to_owned());
                        }
                    }
                    flag if flag.starts_with('-') => {}
                    _ => parsed.filters.push(arg),
                }
            }
            parsed
        }

        fn matches(&self, name: &str) -> bool {
            if self.ignored {
                // None of the tests is ignored.
                return false;
            }
            let matched = self.filters.is_empty()
                || self.filters.iter().any(|filter| if self.exact { name == filter } else { name.contains(filter) });
            if !matched {
                return false;
            }
            !self.skips.iter().any(|skip| if self.exact { name == skip } else { name.contains(skip) })
        }
    }

    fn emit_json(line: &str) {
        println!("{line}");
        let _ = std::io::stdout().flush();
    }

    /// Lists the tests for `--list`, as libtest and cargo-nextest's custom
    /// harnesses do. Otherwise runs each matching test on a thread while the
    /// main thread runs its run loop (when this harness owns the process's main
    /// thread); then the one test that needs the main thread to run none.
    pub(crate) fn main() {
        let args = Args::parse();
        // Under the iOS test host, UIKit owns the process's main thread and
        // already pumps its run loop while the test binary's `main` runs on a
        // worker thread. Only list and run `WITHOUT_RUN_LOOP` (and pump the
        // main run loop ourselves) when this harness controls the main thread.
        // SAFETY: `pthread_main_np` is a thread-safe libSystem query.
        let on_main_thread = unsafe { pthread_main_np() } != 0;
        let mut available: Vec<(&str, fn(), bool)> =
            TESTS.iter().map(|&(name, test)| (name, test, on_main_thread)).collect();
        if on_main_thread {
            available.push((WITHOUT_RUN_LOOP, a_main_thread_without_a_run_loop_fails_the_video, false));
        }
        let total = available.len();
        let selected: Vec<(&str, fn(), bool)> =
            available.into_iter().filter(|&(name, _, _)| args.matches(name)).collect();
        let filtered_out = total - selected.len();

        if args.list {
            if args.json {
                emit_json(r#"{"type":"suite","event":"discovery"}"#);
                for &(name, _, _) in &selected {
                    emit_json(&format!(r#"{{"type":"test","event":"discovered","name":"{name}","ignore":false}}"#));
                }
                emit_json(&format!(
                    r#"{{"type":"suite","event":"completed","tests":{n},"benchmarks":0,"total":{n},"ignored":0}}"#,
                    n = selected.len()
                ));
            } else {
                for &(name, _, _) in &selected {
                    println!("{name}: test");
                }
            }
            return;
        }

        if args.json {
            emit_json(&format!(r#"{{"type":"suite","event":"started","test_count":{}}}"#, selected.len()));
        }
        let suite_start = Instant::now();
        let mut failed = Vec::new();
        for &(name, test, spin) in &selected {
            if args.json {
                emit_json(&format!(r#"{{"type":"test","event":"started","name":"{name}"}}"#));
            }
            let start = Instant::now();
            let thread = std::thread::Builder::new().name(name.to_owned()).spawn(test).expect("a test thread");
            while spin && !thread.is_finished() {
                // SAFETY: CoreFoundation's default mode, on the main thread.
                unsafe { CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.01, 0) };
            }
            let passed = thread.join().is_ok();
            let elapsed = start.elapsed().as_secs_f64();
            if args.json {
                let event = if passed { "ok" } else { "failed" };
                if args.report_time {
                    emit_json(&format!(r#"{{"type":"test","event":"{event}","name":"{name}","exec_time":{elapsed}}}"#));
                } else {
                    emit_json(&format!(r#"{{"type":"test","event":"{event}","name":"{name}"}}"#));
                }
            } else {
                println!("test {name} ... {}", if passed { "ok" } else { "FAILED" });
            }
            if !passed {
                failed.push(name.to_owned());
            }
        }
        let suite_elapsed = suite_start.elapsed().as_secs_f64();
        let passed = selected.len() - failed.len();
        if args.json {
            let event = if failed.is_empty() { "ok" } else { "failed" };
            if args.report_time {
                emit_json(&format!(
                    r#"{{"type":"suite","event":"{event}","passed":{passed},"failed":{},"ignored":0,"measured":0,"filtered_out":{filtered_out},"exec_time":{suite_elapsed}}}"#,
                    failed.len()
                ));
            } else {
                emit_json(&format!(
                    r#"{{"type":"suite","event":"{event}","passed":{passed},"failed":{},"ignored":0,"measured":0,"filtered_out":{filtered_out}}}"#,
                    failed.len()
                ));
            }
        } else {
            println!("\n{passed} passed, {} failed", failed.len());
            if !failed.is_empty() {
                println!("failures: {failed:?}");
            }
        }
        if !failed.is_empty() {
            std::process::exit(1);
        }
    }

    /// Unknown URLs stay pending until the player cancels them.
    struct Files(mpsc::Sender<Responder>);

    const INVALID: &str = "https://example.com/bogus.mp4?token=private";

    impl FileSource for Files {
        fn load(&self, resource: &Resource, responder: Responder) {
            let bytes: &[u8] = match resource.url.as_str() {
                "https://example.com/quarters.mp4" => &QUARTERS,
                INVALID => &[0; 2048],
                _ => {
                    let _ = self.0.send(responder);
                    return;
                }
            };
            let (first, last) = resource.data_range.unwrap_or((0, u64::MAX - 1));
            let data = bytes.iter().copied().skip(first as usize).take((last - first + 1) as usize).collect();
            let response = Response {
                body: mln_engine::storage::ResponseBody::Data(Arc::new(data)),
                total_size: Some(bytes.len() as u64),
                ..Response::default()
            };
            std::thread::spawn(move || responder.send(response));
        }

        fn can_request(&self, _resource: &Resource) -> bool {
            true
        }
    }

    /// A slot's frames and failures, as they arrive.
    #[derive(Default)]
    struct Arrivals {
        count: Mutex<u64>,
        arrived: Condvar,
    }

    /// Opens `urls` on the platform's player, with the frames going to a
    /// new slot, which refuses GPU frames first if `cpu`.
    fn open(urls: &[&str], cpu: bool) -> (Box<dyn VideoPlayer>, Watched) {
        let slot = FrameSlot::new();
        if cpu {
            slot.refuse_gpu_frames();
        }
        let arrivals = Arc::new(Arrivals::default());
        let woken = Arc::clone(&arrivals);
        slot.set_waker(Some(Arc::new(move || {
            *woken.count.lock() += 1;
            woken.arrived.notify_all();
        })));
        let (files, pending) = mpsc::channel();
        let player = platform_players()
            .open(OpenRequest {
                urls: urls.iter().map(|&url| url.to_owned()).collect(),
                file_source: Some(Arc::new(Files(files))),
                frames: FrameSink::new(Arc::clone(&slot)),
                url_transform: None,
            })
            .expect("a player");
        (player, Watched { slot, arrivals, pending })
    }

    /// A slot, and what wakes the tests that wait on it.
    struct Watched {
        slot: Arc<FrameSlot>,
        arrivals: Arc<Arrivals>,
        pending: mpsc::Receiver<Responder>,
    }

    impl std::ops::Deref for Watched {
        type Target = FrameSlot;

        fn deref(&self) -> &FrameSlot {
            &self.slot
        }
    }

    impl Watched {
        /// Waits, waking with each frame and failure, for `until` to return
        /// something.
        fn wait<T>(&self, _what: &str, mut until: impl FnMut(&FrameSlot) -> Option<T>) -> T {
            let mut count = self.arrivals.count.lock();
            loop {
                if let Some(value) = until(&self.slot) {
                    return value;
                }
                self.arrivals.arrived.wait(&mut count);
            }
        }

        /// Waits for a frame newer than generation `seen` that `accept`
        /// takes.
        fn frame_after(&self, seen: u64, accept: impl Fn(&VideoFrame) -> bool) -> Newest {
            self.wait("a frame", |slot| {
                slot.newer_than(seen).filter(|newest| newest.generation > seen && accept(&newest.frame))
            })
        }

        fn generation(&self) -> u64 {
            self.slot.newest().map_or(0, |newest| newest.generation)
        }
    }

    /// The RGB color at `(x, y)` of NV12 planes.
    fn nv12_rgb(luma: &CpuPlane, uv: &CpuPlane, color: YuvColor, x: usize, y: usize) -> [u8; 3] {
        let sample = [
            f32::from(luma.data[y * luma.stride + x]) / 255.0,
            f32::from(uv.data[y / 2 * uv.stride + x / 2 * 2]) / 255.0,
            f32::from(uv.data[y / 2 * uv.stride + x / 2 * 2 + 1]) / 255.0,
            1.0,
        ];
        color.to_rgb_rows().map(|row| {
            let value: f32 = row.iter().zip(sample).map(|(weight, sample)| weight * sample).sum();
            (value * 255.0).round().clamp(0.0, 255.0) as u8
        })
    }

    /// Checks the center of each quarter of a `SIZE` frame, whose colors
    /// `rgb_at` reads, against `colors`, within what H.264 changes.
    fn assert_quarters(time: Option<f64>, colors: [[u8; 3]; 4], rgb_at: impl Fn(usize, usize) -> [u8; 3]) {
        let (width, height) = (SIZE.width as usize, SIZE.height as usize);
        for (index, (x, y)) in [(1, 1), (3, 1), (1, 3), (3, 3)].into_iter().enumerate() {
            let actual = rgb_at(width * x / 4, height * y / 4);
            let close = actual.iter().zip(colors[index]).all(|(&a, e)| a.abs_diff(e) <= 24);
            assert!(close, "quarter {index} at {time:?}s: {actual:?}, expected {:?}", colors[index]);
        }
    }

    /// Checks a frame in memory's size and quarters.
    fn assert_frame(frame: &VideoFrame, colors: [[u8; 3]; 4]) {
        assert_eq!(SIZE, frame.size);
        let VideoPixels::Nv12 { y, uv, color } = &frame.pixels else {
            panic!("an NV12 frame in memory, not {:?}", frame.pixels);
        };
        assert_quarters(frame.time, colors, |px, py| nv12_rgb(y, uv, *color, px, py));
    }

    /// The colors of the frame at `time`.
    fn colors_at(time: f64) -> [[u8; 3]; 4] {
        if time < 1.0 { FIRST } else { SECOND }
    }

    fn frames_in_memory_arrive_with_the_videos_size_and_colors() {
        let (_player, slot) = open(&["https://example.com/quarters.mp4"], true);
        let newest = slot.frame_after(0, |_| true);
        assert_frame(&newest.frame, colors_at(newest.frame.time.expect("a frame time")));
    }

    fn frames_on_the_gpu_are_iosurface_backed_pixel_buffers() {
        let (_player, slot) = open(&["https://example.com/quarters.mp4"], false);
        let newest = slot.frame_after(0, |_| true);
        assert_eq!(SIZE, newest.frame.size);
        let VideoPixels::Gpu(native) = &newest.frame.pixels else { panic!("expected a GPU frame") };
        let Some(GpuFrame::CvPixelBuffer { buffer, color }) = native.downcast_ref::<GpuFrame>() else {
            panic!("a CVPixelBuffer frame, not {:?}", newest.frame.pixels);
        };
        // SAFETY: the frame holds the buffer.
        let buffer = unsafe { &*buffer.as_ptr().cast::<CVPixelBuffer>() };
        assert!(CVPixelBufferGetIOSurface(Some(buffer)).is_some(), "an IOSurface-backed buffer");
        assert_eq!(YuvRange::Limited, color.range);
        // SAFETY: a valid buffer, unlocked below.
        let locked = unsafe { CVPixelBufferLockBaseAddress(buffer, CVPixelBufferLockFlags::ReadOnly) };
        assert_eq!(kCVReturnSuccess, locked);
        let plane = |index| {
            let stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, index);
            let rows = CVPixelBufferGetHeightOfPlane(buffer, index);
            let base = CVPixelBufferGetBaseAddressOfPlane(buffer, index).cast::<u8>();
            // SAFETY: the locked plane has `rows` rows of `stride` bytes.
            CpuPlane { data: unsafe { std::slice::from_raw_parts(base, stride * rows) }.to_vec(), stride }
        };
        let (y, uv) = (plane(0), plane(1));
        // SAFETY: locked above.
        unsafe { CVPixelBufferUnlockBaseAddress(buffer, CVPixelBufferLockFlags::ReadOnly) };
        let time = newest.frame.time.unwrap_or(0.0);
        assert_quarters(newest.frame.time, colors_at(time), |px, py| nv12_rgb(&y, &uv, *color, px, py));
    }

    fn a_paused_video_sends_the_frame_it_seeks_to() {
        let (mut player, slot) = open(&["https://example.com/quarters.mp4"], true);
        player.pause();
        for target in [Duration::from_millis(1500), Duration::from_millis(250)] {
            let seen = slot.generation();
            player.seek(target);
            let target = target.as_secs_f64();
            let newest = slot.frame_after(seen, |frame| frame.time.is_some_and(|time| (time - target).abs() < 0.15));
            assert_frame(&newest.frame, colors_at(target));
        }
        let seen = slot.generation();
        player.play();
        slot.frame_after(seen, |frame| frame.time.is_some_and(|time| time > 0.5));
    }

    /// A paused video whose renderer refuses its GPU frame sends that frame
    /// again in memory, as no other comes.
    fn a_refused_gpu_frame_comes_again_in_memory() {
        let (mut player, slot) = open(&["https://example.com/quarters.mp4"], false);
        slot.frame_after(0, |_| true);
        player.pause();
        player.seek(Duration::from_millis(1500));
        let paused = slot.frame_after(0, |frame| frame.time.is_some_and(|time| (time - 1.5).abs() < 0.15));
        assert!(matches!(paused.frame.pixels, VideoPixels::Gpu(_)), "{:?}", paused.frame.pixels);
        slot.slot.refuse_gpu_frames();
        let again = slot.frame_after(paused.generation, |_| true);
        assert_eq!(paused.frame.time, again.frame.time);
        assert_frame(&again.frame, SECOND);
    }

    fn the_video_loops() {
        let (_player, slot) = open(&["https://example.com/quarters.mp4"], true);
        let first = slot.frame_after(0, |_| true);
        let late = slot.frame_after(first.generation, |frame| frame.time.is_some_and(|time| time > 1.5));
        let late_time = late.frame.time.unwrap_or(0.0);
        slot.frame_after(late.generation, |frame| frame.time.is_some_and(|time| time < late_time - 1.0));
    }

    fn a_file_that_isnt_a_video_fails() {
        let (_player, slot) = open(&[INVALID], true);
        let failure = slot.wait("a failure", FrameSlot::failure);
        assert!(!failure.contains("private") && !failure.contains("example.com"), "{failure}");
        // The failed player releases storage even while its handle is alive.
        assert!(slot.pending.recv().is_err());
        assert!(slot.newest().is_none());
    }

    fn the_first_url_that_plays_plays() {
        let (_player, slot) = open(&[INVALID, "https://example.com/quarters.mp4"], true);
        let newest = slot.frame_after(0, |_| true);
        assert_eq!(SIZE, newest.frame.size);
        assert_eq!(None, slot.failure());
    }

    fn dropping_a_player_releases_storage_and_cancels_pending_reads() {
        let (player, slot) = open(&["https://example.com/quarters.mp4"], true);
        slot.frame_after(0, |_| true);
        drop(player);
        assert!(slot.pending.recv().is_err());

        let (player, slot) = open(&["https://example.com/never.mp4"], true);
        let pending = slot.pending.recv().unwrap();
        let (cancel, cancelled) = mpsc::channel();
        pending.on_cancel(move || cancel.send(()).unwrap());
        drop(player);
        cancelled.recv().unwrap();
        assert!(pending.is_cancelled());
    }

    /// Run without the main thread's run loop, as a command-line render
    /// would: the video fails rather than keep a still render waiting.
    fn a_main_thread_without_a_run_loop_fails_the_video() {
        let (_player, slot) = open(&["https://example.com/quarters.mp4"], true);
        let failure = slot.wait("a failure", FrameSlot::failure);
        assert!(failure.contains("run loop"), "{failure}");
    }
}
