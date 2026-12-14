//! The threads mln-rs starts, and the waits for them to end.
//!
//! A runtime or a render session owns library threads, which [`spawn`]
//! starts, and a [`Joined`] waits for one to end when it drops on a host's
//! thread. On a library thread it doesn't wait, since the thread it would
//! wait for could be waiting for this one: it leaves it to end alone.

use std::cell::Cell;
use std::thread::JoinHandle;

use parking_lot::Mutex;

/// The stack size of every thread mln-rs starts. Parsing and evaluating
/// style JSON, filters and expressions recurses once per nesting level, so
/// a thread gets this much whatever `RUST_MIN_STACK` or the platform's
/// default would give it.
pub(crate) const STACK_SIZE: usize = 2 * 1024 * 1024;

// Workaround for OpenJDK HotSpot bug JDK-8394484 ("C2 stack bang on Windows
// can lead to non-recoverable crash"):
// - Upstream bug: https://bugs.openjdk.org/browse/JDK-8394484
// - Upstream fix: https://github.com/openjdk/jdk/pull/33729
//
// On Windows, `std::thread::Builder::stack_size` reserves `STACK_SIZE` bytes
// but only commits a small initial region (~12 KiB) followed by a single
// `PAGE_GUARD` page. When a library thread (such as `Runtime`) executes a
// C2-compiled JVM Foreign Function & Memory (FFM) upcall, HotSpot's C2 stack
// bang writes past the guard page directly into `MEM_RESERVE` (up to
// `StackShadowPages`, ~68-80 KiB). HotSpot's top-level exception filter
// commits through the faulting address with `VirtualAlloc(MEM_COMMIT)`,
// overwriting the `PAGE_GUARD` page without updating `TEB->StackLimit` or
// placing a new guard page below it. Subsequent native calls on the same
// thread (such as Vulkan/DXCore loader initialization) then cross into
// uncommitted `MEM_RESERVE` without a guard page and crash the process with
// `STATUS_ACCESS_VIOLATION` (`0xC0000005`).
//
// Precommitting 256 KiB sequentially in steps smaller than a 4 KiB page
// triggers Windows' normal guard-page stack expansion before any FFM upcall
// runs, keeping `StackShadowPages` inside committed stack memory and leaving
// the guard page intact below it.
//
// Removal condition: remove this workaround once every supported Windows JDK
// release (Java 25 LTS updates and later) ships the fix for JDK-8394484.
#[cfg(windows)]
const WINDOWS_INITIAL_STACK_COMMIT: usize = 256 * 1024;

#[cfg(windows)]
const WINDOWS_STACK_PROBE_STEP: usize = 2048;

#[cfg(windows)]
#[inline(never)]
fn precommit_windows_stack(steps: usize) {
    if steps == 0 {
        return;
    }
    let mut chunk = [0u8; WINDOWS_STACK_PROBE_STEP];
    std::hint::black_box(&mut chunk);
    precommit_windows_stack(steps - 1);
    std::hint::black_box(&chunk);
}

// Workaround for a deadlock between the Windows loader lock and a Java VM's
// safepoints.
//
// A Java VM attaches a library thread the first time the thread calls a JVM
// Foreign Function & Memory (FFM) upcall, and detaches it from a thread-local
// destructor as the thread exits. Windows runs that destructor while the
// exiting thread holds the loader lock. The detach waits for any safepoint in
// progress, and that safepoint can wait for a Java thread that has just
// started, which can't run until it takes the loader lock. The whole VM then
// stops: no Java thread runs again, so not even a thread dump can report it.
//
// A library thread that ends detaches from the VM itself, as its last work and
// before the loader lock is held, so the destructor finds nothing to detach.
// Detaching a thread that the VM never attached does nothing.
#[cfg(windows)]
#[expect(unsafe_code, reason = "the Java VM's invocation API is the FFI here")]
mod java_vm {
    use std::ffi::c_void;

    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    use windows_sys::w;

    /// JNI's `JNIInvokeInterface_`, up to the function this calls.
    #[repr(C)]
    struct InvokeInterface {
        reserved: [*mut c_void; 3],
        destroy_java_vm: *mut c_void,
        attach_current_thread: *mut c_void,
        detach_current_thread: unsafe extern "system" fn(*mut JavaVm) -> i32,
    }

    /// JNI's `JavaVM`.
    type JavaVm = *const InvokeInterface;

    type GetCreatedJavaVms = unsafe extern "system" fn(*mut *mut JavaVm, i32, *mut i32) -> i32;

    /// Detaches the current thread from the process's Java VM when it drops.
    pub(super) struct DetachOnDrop;

    impl Drop for DetachOnDrop {
        fn drop(&mut self) {
            // SAFETY: `jvm.dll` exports `JNI_GetCreatedJavaVMs` with this
            // signature, and the VM it reports stays alive while the process
            // runs. `DetachCurrentThread` accepts a thread that isn't
            // attached. Nothing on this thread runs Java code here, since the
            // thread's work has returned.
            unsafe {
                let module = GetModuleHandleW(w!("jvm.dll"));
                if module.is_null() {
                    return;
                }
                let Some(get_created) = GetProcAddress(module, c"JNI_GetCreatedJavaVMs".as_ptr().cast()) else {
                    return;
                };
                let get_created: GetCreatedJavaVms = std::mem::transmute(get_created);
                let mut vm: *mut JavaVm = std::ptr::null_mut();
                let mut count = 0;
                if get_created(&raw mut vm, 1, &raw mut count) != 0 || count < 1 || vm.is_null() {
                    return;
                }
                let _ = ((**vm).detach_current_thread)(vm);
            }
        }
    }
}

/// A builder for a thread named `name` with a `STACK_SIZE` stack. It isn't a
/// library thread: a [`Joined`] that drops on it waits, so a thread that a
/// runtime's or a session's work may wait for starts with [`spawn`].
pub fn builder(name: impl Into<String>) -> std::thread::Builder {
    std::thread::Builder::new().name(name.into()).stack_size(STACK_SIZE)
}

/// How soon the operating system runs a thread that is ready to run.
///
/// Every thread that mln-rs starts sets its own. On Android and Linux a
/// thread starts with the nice value of the thread that started it, so one
/// started from a display thread would otherwise keep the display's
/// priority, and one that a host starts from its UI thread would take the
/// UI's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Priority {
    /// An app's default: nice 0 on Android and Linux, the default
    /// quality-of-service class on Apple's platforms, and
    /// `THREAD_PRIORITY_NORMAL` on Windows.
    #[default]
    Normal,
    /// The priority of the threads that make a display's frames, ahead of
    /// normal threads and on the fast cores of a processor that has slow
    /// ones: nice -8 on Android (-4 if that's denied), nice -4 on Linux
    /// where the process may raise its priority, the user-interactive
    /// quality-of-service class on Apple's platforms, and
    /// `THREAD_PRIORITY_ABOVE_NORMAL` on Windows.
    Display,
}

/// Sets the current thread's priority as far as the operating system lets
/// it, and leaves it as it is where it doesn't. Other systems, and the
/// browser, keep their default.
pub(crate) fn set_current_priority(priority: Priority) {
    os::set_current_priority(priority);
}

// Linux's nice value is a thread's own: `PRIO_PROCESS` with id 0 is the
// calling thread.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[expect(unsafe_code, reason = "setpriority is the FFI here")]
mod os {
    use super::Priority;

    /// The nice values to try for a display thread, most urgent first:
    /// Android's `ANDROID_PRIORITY_URGENT_DISPLAY` and
    /// `ANDROID_PRIORITY_DISPLAY`.
    #[cfg(target_os = "android")]
    const DISPLAY: &[libc::c_int] = &[-8, -4];
    /// Unprivileged desktops usually deny any nice below 0.
    #[cfg(not(target_os = "android"))]
    const DISPLAY: &[libc::c_int] = &[-4];

    pub(super) fn set_current_priority(priority: Priority) {
        let nices = match priority {
            Priority::Normal => &[0],
            Priority::Display => DISPLAY,
        };
        for &nice in nices {
            // SAFETY: sets the calling thread's own nice value.
            if unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, nice) } == 0 {
                return;
            }
        }
    }
}

#[cfg(target_vendor = "apple")]
#[expect(unsafe_code, reason = "pthread's quality-of-service classes are the FFI here")]
mod os {
    use libc::qos_class_t::{QOS_CLASS_DEFAULT, QOS_CLASS_USER_INTERACTIVE};

    use super::Priority;

    pub(super) fn set_current_priority(priority: Priority) {
        let class = match priority {
            Priority::Normal => QOS_CLASS_DEFAULT,
            Priority::Display => QOS_CLASS_USER_INTERACTIVE,
        };
        // SAFETY: sets the calling thread's own class.
        let _ = unsafe { libc::pthread_set_qos_class_self_np(class, 0) };
    }
}

#[cfg(windows)]
#[expect(unsafe_code, reason = "the Win32 thread priorities are the FFI here")]
mod os {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL,
    };

    use super::Priority;

    pub(super) fn set_current_priority(priority: Priority) {
        let level = match priority {
            Priority::Normal => THREAD_PRIORITY_NORMAL,
            Priority::Display => THREAD_PRIORITY_ABOVE_NORMAL,
        };
        // SAFETY: the pseudo-handle names the calling thread and needs no
        // closing.
        let _ = unsafe { SetThreadPriority(GetCurrentThread(), level) };
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple", windows)))]
mod os {
    use super::Priority;

    pub(super) fn set_current_priority(_: Priority) {}
}

/// Starts a library thread named `name`, with a `STACK_SIZE` stack and
/// [`Priority::Normal`], that runs `work`.
///
/// # Errors
///
/// Fails when the operating system can't start the thread.
pub fn spawn<T: Send + 'static>(
    name: impl Into<String>,
    work: impl FnOnce() -> T + Send + 'static,
) -> std::io::Result<JoinHandle<T>> {
    spawn_with_priority(name, Priority::Normal, work)
}

/// Starts a library thread named `name`, with a `STACK_SIZE` stack and
/// `priority`, that runs `work`. On Windows, the thread detaches from the
/// process's Java VM, if it has one, once `work` returns or panics.
///
/// # Errors
///
/// Fails when the operating system can't start the thread. A priority that
/// the operating system denies leaves the thread the one it started with.
pub fn spawn_with_priority<T: Send + 'static>(
    name: impl Into<String>,
    priority: Priority,
    work: impl FnOnce() -> T + Send + 'static,
) -> std::io::Result<JoinHandle<T>> {
    builder(name).spawn(move || {
        #[cfg(windows)]
        precommit_windows_stack(WINDOWS_INITIAL_STACK_COMMIT / WINDOWS_STACK_PROBE_STEP);
        set_current_priority(priority);
        LIBRARY.with(|library| library.set(true));
        #[cfg(windows)]
        let _detach = java_vm::DetachOnDrop;
        work()
    })
}

thread_local! {
    /// Whether [`spawn`] started this thread.
    static LIBRARY: Cell<bool> = const { Cell::new(false) };
}

/// Whether the current thread was started by [`spawn`].
#[cfg(not(target_family = "wasm"))]
#[must_use]
pub fn is_library_thread() -> bool {
    LIBRARY.try_with(Cell::get).unwrap_or(false)
}

/// A library thread that ends by itself once its owner lets go of it, which
/// this waits for when it drops on a host's thread, unless it was
/// [`detach`](Self::detach)ed. On a library thread, whose locals are still
/// there, the drop leaves the thread to end alone.
#[derive(Debug)]
pub struct Joined(Mutex<Option<JoinHandle<()>>>);

impl Joined {
    /// Waits for `thread` when this drops on a host's thread.
    #[must_use]
    pub fn new(thread: JoinHandle<()>) -> Joined {
        Joined(Mutex::new(Some(thread)))
    }

    /// Leaves the thread to end alone: the drop no longer waits for it.
    pub fn detach(&self) {
        self.0.lock().take();
    }

    /// Takes the thread handle out so another owner can join it instead of
    /// `Drop`.
    #[must_use]
    pub fn take(&self) -> Option<JoinHandle<()>> {
        self.0.lock().take()
    }
}

impl Drop for Joined {
    fn drop(&mut self) {
        let Some(thread) = self.0.get_mut().take() else { return };
        if !LIBRARY.try_with(Cell::get).unwrap_or(false) {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};

    use super::*;

    #[test]
    fn names_the_thread() {
        let name = builder("parse").spawn(|| std::thread::current().name().map(str::to_owned)).unwrap().join();
        assert_eq!(name.unwrap().as_deref(), Some("parse"));
    }

    /// A library thread that ends once `gate` closes, and the flag that it
    /// sets as it ends.
    fn gated() -> (Joined, mpsc::Sender<()>, Arc<AtomicBool>) {
        let (open, gate) = mpsc::channel::<()>();
        let ended = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&ended);
        let thread = spawn("gated", move || {
            let _ = gate.recv();
            flag.store(true, Ordering::SeqCst);
        })
        .unwrap();
        (Joined::new(thread), open, ended)
    }

    #[test]
    fn a_drop_on_a_host_thread_waits_for_the_thread() {
        let (joined, open, ended) = gated();
        drop(open);
        drop(joined);
        assert!(ended.load(Ordering::SeqCst));
    }

    #[test]
    fn a_drop_on_a_library_thread_leaves_the_thread() {
        let (joined, open, ended) = gated();
        let owner = spawn("owner", move || drop(joined)).unwrap();
        owner.join().unwrap();
        assert!(!ended.load(Ordering::SeqCst));
        drop(open);
    }

    #[test]
    fn a_drop_on_the_thread_itself_leaves_it() {
        let (joined, joined_here) = mpsc::channel::<Joined>();
        let thread = spawn("itself", move || drop(joined_here.recv().unwrap())).unwrap();
        joined.send(Joined::new(thread)).unwrap();
        // The thread ends, and nothing waits for it.
        drop(joined);
    }

    /// The priorities of a display thread and of a normal thread that it
    /// starts, each as the thread reads its own, on the platforms whose
    /// priorities a test below reads.
    #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android", windows))]
    fn display_then_normal<P: Send + 'static>(read: fn() -> P) -> (P, P) {
        spawn_with_priority("display", Priority::Display, move || {
            let normal = spawn("normal", read).unwrap().join().unwrap();
            (read(), normal)
        })
        .unwrap()
        .join()
        .unwrap()
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    #[expect(unsafe_code, reason = "pthread's quality-of-service classes are the FFI here")]
    fn a_normal_thread_started_by_a_display_thread_has_the_default_class() {
        use libc::qos_class_t::{QOS_CLASS_DEFAULT, QOS_CLASS_UNSPECIFIED, QOS_CLASS_USER_INTERACTIVE};
        fn class() -> libc::qos_class_t {
            let mut class = QOS_CLASS_UNSPECIFIED;
            let mut relative = 0;
            // SAFETY: reads the calling thread's own class into locals.
            unsafe { libc::pthread_get_qos_class_np(libc::pthread_self(), &raw mut class, &raw mut relative) };
            class
        }
        let (display, normal) = display_then_normal(class);
        assert!(matches!(display, QOS_CLASS_USER_INTERACTIVE));
        assert!(matches!(normal, QOS_CLASS_DEFAULT));
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    #[expect(unsafe_code, reason = "getpriority is the FFI here")]
    fn a_normal_thread_started_by_a_display_thread_drops_its_nice_value() {
        fn nice() -> libc::c_int {
            // SAFETY: reads the calling thread's own nice value.
            unsafe { libc::getpriority(libc::PRIO_PROCESS, 0) }
        }
        let (display, normal) = display_then_normal(nice);
        // Unprivileged Linux denies a display thread its nice value, and
        // then neither thread drops below the test's.
        assert!(display <= 0);
        assert!(normal >= 0);
    }

    #[cfg(windows)]
    #[test]
    #[expect(unsafe_code, reason = "the Win32 thread priorities are the FFI here")]
    fn a_normal_thread_started_by_a_display_thread_has_the_normal_priority() {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL,
        };
        fn level() -> i32 {
            // SAFETY: the pseudo-handle names the calling thread.
            unsafe { GetThreadPriority(GetCurrentThread()) }
        }
        let (display, normal) = display_then_normal(level);
        assert_eq!(display, THREAD_PRIORITY_ABOVE_NORMAL);
        assert_eq!(normal, THREAD_PRIORITY_NORMAL);
    }

    #[test]
    fn a_detached_thread_is_left_to_end_alone() {
        let (joined, open, ended) = gated();
        joined.detach();
        drop(joined);
        assert!(!ended.load(Ordering::SeqCst));
        drop(open);
    }
}
