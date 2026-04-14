#pragma once

void launchSobelKernel(
    unsigned char* d_input,
    unsigned char* d_output,
    int width,
    int height
);
