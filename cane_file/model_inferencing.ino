// =====================================================================
// NATIVE C++ FORWARD PASS (NO TFLM DEPENDENCIES)
// =====================================================================

ModelOutput predict_fall(const float raw_features[8]) {
    // 1. Z-Score Standardization
    float x_scaled[INPUT_DIM];
    for (int i = 0; i < INPUT_DIM; i++) {
        x_scaled[i] = (raw_features[i] - SCALER_MEAN[i]) / SCALER_SCALE[i];
    }

    // 2. Layer 1: Dense (6 -> L1_UNITS, ReLU)
    float h1[L1_UNITS];
    for (int j = 0; j < L1_UNITS; j++) {
        float sum = BIAS_L1[j];
        for (int i = 0; i < INPUT_DIM; i++) {
            sum += x_scaled[i] * WEIGHTS_L1[i][j];
        }
        h1[j] = (sum > 0.0f) ? sum : 0.0f; // ReLU activation
    }

    // 3. Layer 2: Output Dense (L1_UNITS -> 3, Softmax)
    float logits[OUTPUT_DIM];
    float max_logit = -1e9f;
    for (int k = 0; k < OUTPUT_DIM; k++) {
        float sum = BIAS_L2[k];
        for (int j = 0; j < L1_UNITS; j++) {
            sum += h1[j] * WEIGHTS_L2[j][k];
        }
        logits[k] = sum;
        if (logits[k] > max_logit) max_logit = logits[k];
    }

    float sum_exp = 0.0f;
    float exp_logits[OUTPUT_DIM];
    for (int k = 0; k < OUTPUT_DIM; k++) {
        exp_logits[k] = expf(logits[k] - max_logit);
        sum_exp += exp_logits[k];
    }

    // LOG_PRINTF(
    //     "LOGITS -> L0 (Normal): %.2f | L1 (Fall): %.2f | L2 (Still): %.2f\n",
    //     logits[0], logits[1], logits[2]
    // );

    ModelOutput out;
    out.p_normal = exp_logits[0] / sum_exp;
    out.p_fall   = exp_logits[1] / sum_exp;
    out.p_still  = exp_logits[2] / sum_exp;
    return out;
}