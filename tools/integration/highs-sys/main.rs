//! Solves small.mps through highs-sys. Usage: consumer FILE THREADS
use std::ffi::CString;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let file = CString::new(args[1].as_str()).unwrap();
    let threads = args[2].parse().unwrap();
    // SAFETY: one handle, used by one thread between its creation and its destruction, and
    // strings that end in a null character and outlive the calls
    let (status, objective) = unsafe {
        let highs = highs_sys::Highs_create();
        assert_eq!(highs_sys::Highs_setBoolOptionValue(highs, c"output_flag".as_ptr(), 0), 0);
        assert_eq!(highs_sys::Highs_setStringOptionValue(highs, c"presolve".as_ptr(), c"off".as_ptr()), 0);
        assert_eq!(highs_sys::Highs_setIntOptionValue(highs, c"threads".as_ptr(), threads), 0);
        assert_eq!(highs_sys::Highs_readModel(highs, file.as_ptr()), 0);
        assert_eq!(highs_sys::Highs_run(highs), 0);
        let found = (highs_sys::Highs_getModelStatus(highs), highs_sys::Highs_getObjectiveValue(highs));
        highs_sys::Highs_destroy(highs);
        found
    };
    println!("objective={objective}");
    assert_eq!(status, highs_sys::kHighsModelStatusOptimal as i32);
    assert!((objective - 65.0).abs() <= 1e-6);
}
