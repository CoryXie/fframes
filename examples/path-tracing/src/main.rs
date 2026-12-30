use std::process::ExitCode;

use fframes::cli::{self, NoArgs};
use fframes::{EncoderOptions, RenderOptions};
use fframes_skia_renderer::{SkiaFFramesRenderer, SkiaPipelineConfig};
use path_tracing_example::{Film, FilmMedia, HEIGHT, WIDTH};

fn main() -> ExitCode {
    let args = cli::parse::<NoArgs>();
    let media = FilmMedia::new().expect("media");
    let film = Film::default();
    let options = RenderOptions {
        media: Some(&media),
        video_encoder_options: EncoderOptions {
            preferred_encoder: Some("libx264"),
            codec_params: Some(&[("crf", "18"), ("preset", "medium"), ("tune", "film")]),
            ..Default::default()
        },
        ..Default::default()
    };
    let is_preview = matches!(args.command, Some(cli::Command::Preview(_)));
    let command = cli::new(&film, options)
        .args(args)
        .preview(fframes_native_player::cli_preview)
        .default_output("out.mp4");
    if is_preview {
        // The window makes its own GPU context.
        return command.run();
    }

    #[cfg(target_os = "macos")]
    let gpu = fframes_skia_renderer::metal::SkiaMetalCtx::new(WIDTH, HEIGHT).expect("GPU context");
    #[cfg(not(target_os = "macos"))]
    let gpu =
        fframes_skia_renderer::vulkan::SkiaVulkanCtx::new(WIDTH, HEIGHT).expect("GPU context");
    let pipeline = SkiaPipelineConfig::default();
    #[cfg(target_os = "macos")]
    let backend = SkiaFFramesRenderer::new_metal(&gpu, pipeline);
    #[cfg(not(target_os = "macos"))]
    let backend = SkiaFFramesRenderer::new_vulkan(&gpu, pipeline);
    command.backend(backend.expect("skia renderer")).run()
}
