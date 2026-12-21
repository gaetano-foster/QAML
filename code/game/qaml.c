/* qaml.c */
#include "g_local.h"
#include "../botlib/botlib.h"
#include "../botlib/be_aas.h"
#include "../botlib/be_ea.h"
#include "../botlib/be_ai_char.h"
#include "../botlib/be_ai_chat.h"
#include "../botlib/be_ai_gen.h"
#include "../botlib/be_ai_goal.h"
#include "../botlib/be_ai_move.h"
#include "../botlib/be_ai_weap.h"

#include "ai_main.h"
#include "ai_dmq3.h"

#include "mlp.h" 

struct network_state brains[MAX_CLIENTS] = { 0 };
struct network network = { 0 };
int network_initialized = 0;

static int
qaml_firsth(bot_state_t *bs)
{
	int i;
	gentity_t *ent;

	for (i = 0; i < level.maxclients; i++) {
		ent = &g_entities[i];
		if (i == bs->client
			|| !ent->inuse
			|| !ent->client
			|| ent->client->pers.connected != CON_CONNECTED
			|| ent->client->sess.sessionTeam == TEAM_SPECTATOR
			|| ent->health <= 0) {
			continue;
		}
		return i;
	}
	return -1;
}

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

// Detect wall in direction
static float
wall_sensor(bot_state_t *bs, 
	vec3_t direction)
{
	trace_t tr;
	vec3_t end;
	gentity_t *ent;

	ent = &g_entities[bs->entitynum];

	VectorMA(bs->origin, SENSOR_RANGE, direction, end);

	trap_Trace(&tr, bs->origin,
		ent->r.mins, ent->r.maxs, end,
		bs->entitynum, MASK_PLAYERSOLID & ~CONTENTS_BODY);

	if (tr.startsolid || tr.allsolid)
		return 0.0f;

	return tr.fraction;
}

void
mlp_collect_input(bot_state_t *bs, 
	struct network_state *state)
{
	float *inputs;
	float scale;
	int id;
	playerState_t ps;
	vec3_t target_dir, dir, target_angles, forward, right, up, view = {0};
	inputs = state->inputs;
	// for now, just the first player it finds (1v1 servers only)
	id = qaml_firsth(bs);
	inputs[IN_TARGET_VISIBLE] = 0.0f;

	if (id >= 0 && BotAI_GetClientState(id, &ps)) {
		inputs[IN_TARGET_VISIBLE] = BotEntityVisible(
			bs->entitynum, bs->eye, bs->viewangles, 120.0f, id);

		if (inputs[IN_TARGET_VISIBLE] > VISIBILITY_THRESHOLD) {
			inputs[IN_TIME_SINCE_SEEN] = 0;
			VectorCopy(ps.origin, state->target_pos); // record player pos
		}
		else {
			inputs[IN_TIME_SINCE_SEEN] += MEMORY_SPEED * bs->thinktime; // count down memory
			if (inputs[IN_TIME_SINCE_SEEN] > 1.0f)
				inputs[IN_TIME_SINCE_SEEN] = 1.0f;
		}
	}
	else {
		inputs[IN_TIME_SINCE_SEEN] = 1.0f;
	}

	view[YAW] = bs->viewangles[YAW];
	AngleVectors(view, forward, right, up);

	if (inputs[IN_TIME_SINCE_SEEN] < 1.0f) {
		// target relative position
		VectorSubtract(state->target_pos, bs->origin, target_dir);
		inputs[IN_TARGET_FORWARD] = DotProduct(target_dir, forward);
		inputs[IN_TARGET_RIGHT] = DotProduct(target_dir, right);

		scale = 512.0f + sqrt(
			inputs[IN_TARGET_FORWARD] * inputs[IN_TARGET_FORWARD] +
			inputs[IN_TARGET_RIGHT] * inputs[IN_TARGET_RIGHT]);

		inputs[IN_TARGET_FORWARD] /= scale;
		inputs[IN_TARGET_RIGHT] /= scale;

		// target relative vertical aim
		vectoangles(target_dir, target_angles);
		inputs[IN_TARGET_PITCH] = AngleSubtract(target_angles[PITCH],
			bs->viewangles[PITCH]) / 180.0f;
	}
	else {
		inputs[IN_TARGET_FORWARD] = 0.0f;
		inputs[IN_TARGET_RIGHT] = 0.0f;
		inputs[IN_TARGET_PITCH] = 0.0f;
	}

	inputs[IN_CURRENT_PITCH] = AngleSubtract(bs->viewangles[PITCH], 0.0f) / 90.0f;
	// current velocity
	inputs[IN_VELOCITY_FORWARD] = Com_Clamp(-1.0f, 1.0f,
		DotProduct(bs->cur_ps.velocity, forward) / 400.0f);
	inputs[IN_VELOCITY_RIGHT] = Com_Clamp(-1.0f, 1.0f,
		DotProduct(bs->cur_ps.velocity, right) / 400.0f);
	inputs[IN_VELOCITY_UP] = Com_Clamp(-1.0f, 1.0f,
		DotProduct(bs->cur_ps.velocity, up) / 400.0f);
	inputs[IN_GROUNDED] = bs->cur_ps.groundEntityNum != ENTITYNUM_NONE;
	// wall detection
	inputs[IN_WALL_FRONT] = wall_sensor(bs, forward);
	inputs[IN_WALL_RIGHT] = wall_sensor(bs, right);

	VectorNegate(right, dir);
	inputs[IN_WALL_LEFT] = wall_sensor(bs, dir);

	VectorAdd(forward, right, dir);
	VectorNormalize(dir);
	inputs[IN_WALL_FRONT_RIGHT] = wall_sensor(bs, dir);

	VectorSubtract(forward, right, dir);
	VectorNormalize(dir);
	inputs[IN_WALL_FRONT_LEFT] = wall_sensor(bs, dir);
}

void
mlp_apply_output(bot_state_t *bs, 
	struct network_state *state)
{
	float *outputs = state->outputs;
	float speed, turn_rate, pitch;
	vec3_t view = {0}, forward, right, dir;

	// movement
	view[YAW] = bs->viewangles[YAW];
	AngleVectors(view, forward, right, NULL);

	VectorScale(forward, outputs[OUT_FORWARD], dir);
	VectorMA(dir, outputs[OUT_STRAFE], right, dir);

	speed = VectorNormalize(dir);
	speed = Com_Clamp(0.0f, 1.0f, speed) * 400.0f;

	trap_EA_Move(bs->client, dir, speed);

	// camera rotation
	turn_rate = MAX_TURN_RATE * bs->thinktime;

	bs->ideal_viewangles[YAW] = AngleNormalize360(
		bs->viewangles[YAW] + outputs[OUT_YAW] * turn_rate);

	pitch = AngleSubtract(bs->viewangles[PITCH], 0.0f);
	bs->ideal_viewangles[PITCH] = Com_Clamp(-89.0f, 89.0f,
		pitch + outputs[OUT_PITCH] * turn_rate);

	bs->ideal_viewangles[ROLL] = 0.0f;

	// jumping
	if (outputs[OUT_JUMP] > 0.0f
		&& bs->cur_ps.groundEntityNum != ENTITYNUM_NONE)
		trap_EA_Jump(bs->client);
}

void
mlp_init(struct network *network)
{
	int i, j, layer;
	float scale;

	// input -> hidden
	scale = sqrt(6.0f / INPUT_SIZE);

	for (i = 0; i < HIDDEN_SIZE; i++) {
		network->input_biases[i] = 0.0f;

		for (j = 0; j < INPUT_SIZE; j++)
			network->input_weights[i][j] = crandom() * scale;
	}

	// hidden -> hidden
	scale = sqrt(6.0f / HIDDEN_SIZE);

	for (layer = 0; layer < NUM_HIDDEN - 1; layer++) {
		for (i = 0; i < HIDDEN_SIZE; i++) {
			network->hidden_biases[layer][i] = 0.0f;

			for (j = 0; j < HIDDEN_SIZE; j++)
				network->hidden_weights[layer][i][j] = crandom() * scale;
		}
	}

	// hidden -> output
	scale = sqrt(6.0f / (HIDDEN_SIZE + OUTPUT_SIZE));

	for (i = 0; i < OUTPUT_SIZE; i++) {
		network->output_biases[i] = 0.0f;

		for (j = 0; j < HIDDEN_SIZE; j++)
			network->output_weights[i][j] = crandom() * scale;
	}
}

void 
qaml_reset(int client)
{
	memset(&brains[client], 0, sizeof(struct network_state));
	brains[client].inputs[IN_TIME_SINCE_SEEN] = 1.0f;
}

// internal bot logic
void
qaml_think(bot_state_t *bs, 
	float thinktime)
{
	if (BotIsObserver(bs) || BotIntermission(bs))
		return;

	if (BotIsDead(bs)) {
		trap_EA_Respawn(bs->client);
		qaml_reset(bs->client);
		return;
	}

	mlp_collect_input(bs, &brains[bs->client]);
	mlp_forward(&network, &brains[bs->client]);
	mlp_apply_output(bs, &brains[bs->client]);
}
