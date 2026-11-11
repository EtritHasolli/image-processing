# SRCNN learning-rate pilot

Short runs used only to choose the Adam learning rate before the full training run
(3 epochs x 1000 iterations, batch 128, cosine decay over the 3000 iterations, same seed/data):

    python -c "import train_srcnn; train_srcnn.main(['--epochs','3','--max-iters-per-epoch','1000','--lr','<lr>','--tag','pilot_lr<lr>'])"

| lr (conv1, conv2; conv3 = lr/10) | val Y-PSNR after 3000 iters (DIV2K 0801-0810) |
|---|---|
| 3e-3 | 29.592 dB |
| 1e-3 | 29.672 dB  <- chosen |
| 3e-4 | 29.576 dB |

Bicubic on the same validation images: 29.080 dB. Logs: `pilot_lr*_train_log.csv`.
