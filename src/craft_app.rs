use craft_anything_ai::{
    cli_agents::builder_conversation, orchestrator::worker::OrchestratorRuntime, AiHub,
};
use craft_anything_engine::{Engine, Session};
use craft_anything_ui_egui::{CraftApp, KeimKernExtension};
use std::sync::Arc;

fn engine_and_hub() -> (Arc<Engine>, Arc<AiHub>) {
    let settings = craft_anything_engine::settings::Settings::load();
    let mut session = Session::new(settings);
    let runtime_tools = craft_anything_engine::plugins::install(&mut session);
    let mut tools = craft_anything_ai::tools();
    tools.extend(craft_anything_setup::tools::specs());
    let engine = Engine::shared_with(session, tools, runtime_tools);
    let hub = Arc::new(AiHub::new(Arc::clone(&engine)));
    OrchestratorRuntime::install(&engine, &hub);
    (engine, hub)
}

fn build_app() -> CraftApp {
    let (engine, hub) = engine_and_hub();
    let session_factory: crate::fresh_dispatch::SessionFactory = Arc::new(builder_conversation);
    let extension = crate::keimkern_craft_extension::KeimKernCraftExtension::default()
        .with_runtime(Arc::clone(&engine), Arc::clone(&hub), session_factory);
    let mut app = CraftApp::new(engine, hub);
    app.set_keimkern_extension(Box::new(extension));
    #[cfg(target_os = "android")]
    app.set_android_file_dialog(Arc::new(crate::android_picker::CraftAnythingFileDialog));
    app
}

#[cfg(not(target_os = "android"))]
pub fn desktop_main() -> Result<(), Box<dyn std::error::Error>> {
    let options = eframe_37::NativeOptions {
        viewport: egui_37::ViewportBuilder::default()
            .with_title("KeimKern · Craft Anything")
            .with_app_id("com.synthexis.keimkernstudio")
            .with_inner_size([1360.0, 860.0])
            .with_min_inner_size([760.0, 520.0])
            .with_resizable(true)
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe_37::run_native(
        "KeimKern · Craft Anything",
        options,
        Box::new(|cc| {
            let app = build_app();
            CraftApp::setup_context(&cc.egui_ctx);
            Ok(Box::new(app))
        }),
    )?;
    Ok(())
}

#[cfg(target_os = "android")]
pub fn android_main(app: android_activity::AndroidApp) {
    crate::android_picker::install(app.clone());
    let options = eframe_37::NativeOptions {
        android_app: Some(app),
        viewport: egui_37::ViewportBuilder::default()
            .with_title("KeimKern · Craft Anything")
            .with_inner_size([1120.0, 880.0]),
        ..Default::default()
    };
    if let Err(error) = eframe_37::run_native(
        "KeimKern · Craft Anything",
        options,
        Box::new(|cc| {
            let app = build_app();
            CraftApp::setup_context(&cc.egui_ctx);
            Ok(Box::new(app))
        }),
    ) {
        eprintln!("Could not start KeimKern · Craft Anything: {error}");
    }
}
