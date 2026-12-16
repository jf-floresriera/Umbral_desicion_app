# Installs what the R app needs (only once) / Instala lo necesario para la app en R (una sola vez).
# torch is installed for CPU ONLY: no graphics card or video drivers needed.
# torch se instala SOLO para CPU: no necesita tarjeta gráfica ni controladores de video.

# Automatically accept the libtorch download (avoids the "Do you want to continue?" prompt)
Sys.setenv(TORCH_INSTALL = "1")

paquetes <- c("shiny", "bslib", "bsicons", "plotly", "DT", "torch")
faltan <- setdiff(paquetes, rownames(installed.packages()))
if (length(faltan)) install.packages(faltan, repos = "https://cloud.r-project.org")

# Without an NVIDIA graphics card, install_torch() automatically downloads the CPU version.
if (!torch::torch_is_installed()) torch::install_torch()

if (torch::torch_is_installed()) {
  message("✔ torch ready / torch listo: ", paste(dim(torch::torch_randn(2, 3)), collapse = "x"), " (tensor test)")
  message("Run / Ejecuta: shiny::runApp('app_r')")
} else {
  message("✖ torch was not installed; run torch::install_torch() and answer Yes. / torch no quedó instalado; ejecuta torch::install_torch() y responde Yes.")
}
