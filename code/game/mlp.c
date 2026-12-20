#include "mlp.h"

/* Tanh Approximation */
static float
mlp_tanh(float x)
{
    float x2;

    if (x <= -3.0f) return -1.0f;
    if (x >=  3.0f) return  1.0f;

    x2 = x * x;
    return x * (27.0f + x2) / (27.0f + 9.0f * x2);
}

void
mlp_forward(struct network *network, 
	struct network_state *state)
{
    int i, j, layer;
    float sum;

    /* Input -> Hidden */
    for (i = 0; i < HIDDEN_SIZE; i++) {
        sum = network->input_biases[i];

        for (j = 0; j < INPUT_SIZE; j++)
            sum += network->input_weights[i][j] * state->inputs[j];
        /* ReLU Activation */
        state->hidden[0][i] = sum > 0.0f ? sum : 0.0f;
    }

    /* Hidden -> Hidden */
    for (layer = 1; layer < NUM_HIDDEN; layer++) {
        for (i = 0; i < HIDDEN_SIZE; i++) {
            sum = network->hidden_biases[layer - 1][i];

            for (j = 0; j < HIDDEN_SIZE; j++)
                sum += network->hidden_weights[layer - 1][i][j]
                * state->hidden[layer - 1][j];
            /* ReLU Activation */
            state->hidden[layer][i] = sum > 0.0f ? sum : 0.0f;
        }
    }

    /* Hidden -> Output */
    for (i = 0; i < OUTPUT_SIZE; i++) {
        sum = network->output_biases[i];

        for (j = 0; j < HIDDEN_SIZE; j++)
            sum += network->output_weights[i][j]
            * state->hidden[NUM_HIDDEN - 1][j];
        /* Tanh Activation */
        state->outputs[i] = mlp_tanh(sum);
    }
}