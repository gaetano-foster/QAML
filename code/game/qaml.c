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
struct network *network;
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

// Detect edge in direction
static float
edge_sensor(bot_state_t *bs, 
	vec3_t direction)
{
	trace_t tr;
	vec3_t start, end, point = {0};

	// locate a point ahead of the bot
	VectorMA(bs->origin, EDGE_RANGE, direction, start);

	// trace downward past the bot's feet
	VectorCopy(start, end);
	end[2] += g_entities[bs->entitynum].r.mins[2];
	end[2] -= EDGE_DROP;

	trap_Trace(&tr, start, point, point, end,
		bs->entitynum, MASK_PLAYERSOLID & ~CONTENTS_BODY);

	if (tr.startsolid || tr.allsolid)
		return 1.0f;

	return tr.fraction == 1.0f ? 1.0f : 0.0f;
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
	// wall/edge detection
	inputs[IN_WALL_FRONT] = wall_sensor(bs, forward);
	inputs[IN_EDGE_FRONT] = edge_sensor(bs, forward);
	inputs[IN_WALL_RIGHT] = wall_sensor(bs, right);
	inputs[IN_EDGE_RIGHT] = edge_sensor(bs, right);

	VectorNegate(right, dir);
	inputs[IN_WALL_LEFT] = wall_sensor(bs, dir);
	inputs[IN_EDGE_LEFT] = edge_sensor(bs, dir);

	VectorAdd(forward, right, dir);
	VectorNormalize(dir);
	inputs[IN_WALL_FRONT_RIGHT] = wall_sensor(bs, dir);
	inputs[IN_EDGE_FRONT_RIGHT] = edge_sensor(bs, dir);

	VectorSubtract(forward, right, dir);
	VectorNormalize(dir);
	inputs[IN_WALL_FRONT_LEFT] = wall_sensor(bs, dir);
	inputs[IN_EDGE_FRONT_LEFT] = edge_sensor(bs, dir);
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
	if (fabs(outputs[OUT_JUMP]) > JUMP_THRESHOLD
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
mlp_mutate(struct network *network)
{
	int i, j, layer;

	/* Input */
	for (i = 0; i < HIDDEN_SIZE; i++) {
		if (random() <= MUTATION_RATE)
			network->input_biases[i] += crandom() * MUTATION_STRENGTH;

		for (j = 0; j < INPUT_SIZE; j++)
			if (random() <= MUTATION_RATE)
				network->input_weights[i][j] += crandom() * MUTATION_STRENGTH;
	}
	/* Hidden */ 
	for (layer = 0; layer < NUM_HIDDEN - 1; layer++) {
		for (i = 0; i < HIDDEN_SIZE; i++) {
			if (random() <= MUTATION_RATE)
				network->hidden_biases[layer][i] += crandom() * MUTATION_STRENGTH;
			
			for (j = 0; j < HIDDEN_SIZE; j++)
				if (random() <= MUTATION_RATE)
					network->hidden_weights[layer][i][j] += crandom() * MUTATION_STRENGTH;
		}
	}
	/* Output */
	for (i = 0; i < OUTPUT_SIZE; i++) {
		if (random() <= MUTATION_RATE)
			network->output_biases[i] += crandom() * MUTATION_STRENGTH;

		for (j = 0; j < HIDDEN_SIZE; j++)
			if (random() <= MUTATION_RATE)
				network->output_weights[i][j] += crandom() * MUTATION_STRENGTH;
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
	mlp_forward(network, &brains[bs->client]);
	mlp_apply_output(bs, &brains[bs->client]);
}

struct individual {
	struct network network;
	float fitness; // performance score
};

/*
Tracks the progress of the training process.
*/
struct trainer {
	int generation;				// current generation of networks
	int current;				// index of network being evaluated
	float episode_time;			// how long current has been tested in seconds
	float fitness;				// accumulated performance score of current network
	float previous_distance;	// bot's distance to target on previous tick
	int was_dead;				// tracks if bot died
};

static struct individual pool[POPULATION_SIZE];
static struct trainer trainer;

void 
qaml_train_init(void)
{
	int i;

	for (i = 0; i < POPULATION_SIZE; i++) {
		mlp_init(&pool[i].network);
		pool[i].fitness = 0;
	}
	trainer.generation = 0;
	trainer.current = 0;
	trainer.episode_time = 0;
	trainer.fitness = 0;
	trainer.previous_distance = 0;
	trainer.was_dead = 1;
	network = &pool[trainer.current].network;
}

void 
qaml_train_tick(bot_state_t *bs)
{
	float current_distance = 0;
	int id;
	playerState_t ps;
	vec3_t d;
	id = qaml_firsth(bs);

	// think
	qaml_think(bs, bs->thinktime);
	if (id >= 0 && BotAI_GetClientState(id, &ps)) {
		float pitch;
		VectorSubtract(ps.origin, bs->origin, d);
		current_distance = VectorLength(d);
		// calculate fitness
		// currently training bot to follow player and not die
		if (BotIsDead(bs) && !trainer.was_dead) // on dying
			pool[trainer.current].fitness -= DEATH_PENALTY;
		if (trainer.was_dead && !BotIsDead(bs)) // on respawning
			trainer.previous_distance = current_distance;

		trainer.was_dead = BotIsDead(bs); // check if bot died
		// calculate fitness and reset previous distance
		pool[trainer.current].fitness += trainer.previous_distance - current_distance; // move toward target
		pool[trainer.current].fitness += brains[bs->client].inputs[IN_TARGET_VISIBLE] * 100 * bs->thinktime; // look at target
		pool[trainer.current].fitness += brains[bs->client].outputs[OUT_FORWARD] * 10; // punish walking backwards and reward walking forwards
		pitch = fabs(AngleSubtract(bs->viewangles[PITCH], 0.0f));
		if (pitch > 30.0f) pool[trainer.current].fitness -= ((pitch - 30.0f) / 60.0f) * 10 * bs->thinktime; // punish excessive pitch
		pool[trainer.current].fitness -= fabs(brains[bs->client].outputs[OUT_YAW]) * 10 * bs->thinktime; // punish excessive rotation
		pool[trainer.current].fitness -= 
			(brains[bs->client].inputs[IN_EDGE_FRONT]
			+ brains[bs->client].inputs[IN_EDGE_RIGHT]
			+ brains[bs->client].inputs[IN_EDGE_LEFT]
			+ brains[bs->client].inputs[IN_EDGE_FRONT_RIGHT]
			+ brains[bs->client].inputs[IN_EDGE_FRONT_LEFT]) * 100; // avoid edges
		pool->fitness -= fabs(brains[bs->client].outputs[OUT_JUMP]) * 100; // punish excessive jumping
		trainer.previous_distance = current_distance;
	}
	// increment episode time
	trainer.episode_time += bs->thinktime;
	// check for episode end
	if (trainer.episode_time >= EPISODE_TIME) {
		qaml_reset(bs->client);
		trainer.fitness = pool[trainer.current].fitness;
		if (++trainer.current == POPULATION_SIZE) {
			qaml_next_generation();
			return;
		}
		trainer.episode_time = 0;
		trainer.previous_distance = 0;
		trainer.was_dead = 1;
		network = &pool[trainer.current].network;
	}
}

static void
swap(struct individual *x,
	struct individual *y)
{
	struct individual tmp = *x;
	*x = *y;
	*y = tmp;
}

static int
split(int start,
	int end)
{
	float p = pool[end].fitness;
	int k, idx = start;

	for (k = start; k < end; k++)
		if (pool[k].fitness > p)
			swap(&pool[idx++], &pool[k]);

	swap(&pool[idx], &pool[end]);
	return idx;
}

static void
sort(int start,
	int end)
{
	int mid;

	if (start >= end) return;

	mid = split(start, end);
	sort(start, mid - 1);
	sort(mid + 1, end);
}

static void
shuffle_and_zero(void)
{
	int i;

	for (i = POPULATION_SIZE - 1; i > 0; i--)
		swap(&pool[i], &pool[rand() % (i + 1)]);

	for (i = 0; i < POPULATION_SIZE; i++)
		pool[i].fitness = 0;
}

void 
qaml_next_generation(void)
{
	int i;

	sort(0, POPULATION_SIZE - 1);
	
	// set middle mutated versions of top 4
	for (i = 4; i < POPULATION_SIZE - 2; i++) {
		pool[i].network = pool[rand() % 4].network;
		mlp_mutate(&pool[i].network);
	}
	// leave top two alone and mutate 3 and 4
	mlp_mutate(&pool[2].network);
	mlp_mutate(&pool[3].network);
	// initialize the last two networks as random to maintain diversity
	mlp_init(&pool[POPULATION_SIZE - 2].network);
	mlp_init(&pool[POPULATION_SIZE - 1].network);
	// ...
	shuffle_and_zero();
	trainer.generation++;
	trainer.current = 0;
	network = &pool[trainer.current].network;
}