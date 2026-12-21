#ifndef MLP_H
#define MLP_H
#define	HIDDEN_SIZE			    (16)
#define NUM_HIDDEN              (2)
#define MAX_TURN_RATE           (360.0f)
#define VISIBILITY_THRESHOLD    (0.5f)
#define MEMORY_SPEED            (0.1f)
#define SENSOR_RANGE            (512.0f)

extern struct network_state brains[MAX_CLIENTS];
extern struct network network;
extern int network_initialized;

enum network_inputs {
    /* Target Position */
    IN_TARGET_VISIBLE,
    IN_TIME_SINCE_SEEN,
	IN_TARGET_FORWARD,
	IN_TARGET_RIGHT,
    IN_TARGET_PITCH, 
    /* Bot State */
	IN_VELOCITY_FORWARD,
	IN_VELOCITY_RIGHT,
    IN_GROUNDED,
    IN_VELOCITY_UP,
    IN_CURRENT_PITCH, 
    /* Wall Detection */
    IN_WALL_FRONT,
    IN_WALL_FRONT_RIGHT,
    IN_WALL_RIGHT,
    IN_WALL_LEFT,
    IN_WALL_FRONT_LEFT,

    INPUT_SIZE
};

enum network_outputs {
    OUT_FORWARD,
    OUT_STRAFE,
    OUT_PITCH,
    OUT_YAW,
    OUT_JUMP,

    OUTPUT_SIZE
};

struct network {
    float input_weights[HIDDEN_SIZE][INPUT_SIZE];
    float input_biases[HIDDEN_SIZE];

    float hidden_weights[NUM_HIDDEN - 1][HIDDEN_SIZE][HIDDEN_SIZE];
    float hidden_biases[NUM_HIDDEN - 1][HIDDEN_SIZE];

    float output_weights[OUTPUT_SIZE][HIDDEN_SIZE];
    float output_biases[OUTPUT_SIZE];
};

struct network_state {
    float inputs[INPUT_SIZE];
    float hidden[NUM_HIDDEN][HIDDEN_SIZE];
    float outputs[OUTPUT_SIZE];
    vec3_t target_pos; // last known
};

void
mlp_collect_input(bot_state_t *bs, struct network_state *state);

void
mlp_forward(struct network *network, struct network_state *state);

void
mlp_apply_output(bot_state_t *bs, struct network_state *state);

void 
mlp_init(struct network *network);

void 
qaml_reset(int client);

void 
qaml_think(bot_state_t *bs, float thinktime);

#endif