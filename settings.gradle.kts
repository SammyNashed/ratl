rootProject.name = "ratl"

// RATL Core is pure Kotlin/JVM (SPEC 6.1). No Android Gradle plugin is applied
// to ratl-text, ratl-core or ratl-eval, so an `android.*` import is a compile
// error rather than a review comment. ratl-android arrives in M3.
include("ratl-text")
include("ratl-core")
include("ratl-acoustic-ort")
include("ratl-eval")
