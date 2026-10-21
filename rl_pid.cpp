    #include <stdio.h>
    #include <stdlib.h>
    #include <unistd.h>
    #include <math.h>
    #include <time.h>
    #include <stdbool.h>
    #include <signal.h>
    #include <sys/stat.h>
    #include <sys/types.h>
    #include "rp.h"

    // ==========================================
    // CONFIGURATION & HYPERPARAMETERS
    // ==========================================
    #define SCAN_V_START 1.0f 
    #define SCAN_V_END -1.0f 
    #define MAX_DELTA_V 0.0015f 
    #define SCAN_STEP 0.001f 
    #define POWER_WINDOW 0.75f 
    #define CALIB_SAMPLES 5000 
    #define FEEDFORWARD_JUMP 0.00f 

    // PID Constants for Hold Phase
    #define PID_KP -0.06f
    #define PID_KI 0.00f
    #define PID_KD 0.00f
    #define INTEGRAL_LIMIT 0.5f

    // Reward Shaping Macro
    #define REWARD_SCALE 1.0f 

    // RL & GAE Hyperparameters
    #define TOTAL_STATE_DIM 5 
    #define RFF_DIM 16 
    #define ROLLOUT_STEPS 64 
    #define MAX_EPISODE_STEPS 5000 // Re-introduced for Hunt timeout

    #define GAMMA 0.99f 
    #define GAE_LAMBDA 0.95f 
    #define ALPHA_ACTOR 0.001f 
    #define ALPHA_CRITIC 0.005f 
    #define WEIGHT_DECAY 0.999f 

    // ==========================================
    // GLOBALS
    // ==========================================
    FILE *f_metrics = NULL;

    float in2_max = -10.0f;
    float in2_min = 10.0f;
    float v_max_scan = -10.0f;
    float v_min_scan = 10.0f;
    float v_at_max_power = 0.0f;
    float norm_reward_threshold = 0.0f;

    float v_rl_min = -0.7f;
    float v_rl_max = 0.5f;
    float v_rl_start = 0.5f;

    float rff_W[RFF_DIM][TOTAL_STATE_DIM];
    float rff_b[RFF_DIM];
    float state_vector[TOTAL_STATE_DIM] = {0.0f};
    float prev_norm_in2 = 0.0f;

    float actor_weights[RFF_DIM + 1] = {0.0f};
    float critic_weights[RFF_DIM + 1] = {0.0f};
    float sigma = 0.05f;
    const float SIGMA_DECAY = 0.9995f;
    const float MIN_SIGMA = 0.005f;

    float buf_states[ROLLOUT_STEPS][RFF_DIM];
    float buf_actions[ROLLOUT_STEPS];
    float buf_noises[ROLLOUT_STEPS];
    float buf_rewards[ROLLOUT_STEPS];
    float buf_values[ROLLOUT_STEPS];
    float buf_advantages[ROLLOUT_STEPS];
    float buf_td_targets[ROLLOUT_STEPS];

    // ==========================================
    // UTILITY FUNCTIONS
    // ==========================================
    void handle_sigint(int sig) {
        printf("\n\n[!] Interrupt signal received (Ctrl+C). Cleaning up safely...\n");
        if (f_metrics != NULL) {
            fflush(f_metrics);
            fclose(f_metrics);
            printf("[IO] Successfully closed rl_data/rl_episode_metrics.csv. Data is saved!\n");
        }
        rp_GenOffset(RP_CH_1, 0.0f);
        rp_GenOutDisable(RP_CH_1);
        rp_Release();
        exit(0);
    }

    float sample_gaussian() {
        float u1 = (float)rand() / (float)RAND_MAX;
        float u2 = (float)rand() / (float)RAND_MAX;
        if (u1 < 1e-6f) u1 = 1e-6f;
        return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * M_PI * u2);
    }

    void init_rff() {
        float stddev = sqrtf(2.0f / 1.0f); 
        for (int i = 0; i < RFF_DIM; i++) {
            rff_b[i] = ((float)rand() / (float)RAND_MAX) * 2.0f * M_PI;
            for (int j = 0; j < TOTAL_STATE_DIM; j++) {
                rff_W[i][j] = sample_gaussian() * stddev;
            }
        }
    }

    void compute_rff_features(float* out_phi) {
        float scale = sqrtf(2.0f / (float)RFF_DIM);
        for (int i = 0; i < RFF_DIM; i++) {
            float dot = 0.0f;
            for (int j = 0; j < TOTAL_STATE_DIM; j++) {
                dot += rff_W[i][j] * state_vector[j];
            }
            out_phi[i] = scale * cosf(dot + rff_b[i]);
        }
    }

    float compute_state_value(float* phi) {
        float v = critic_weights[0];
        for (int i = 0; i < RFF_DIM; i++) {
            v += critic_weights[i + 1] * phi[i];
        }
        return v;
    }

    // ==========================================
    // CALIBRATION & STATE UPDATES
    // ==========================================
    void run_calibration_scan() {
        printf("\n========================================\n");
        printf(" STARTING PHYSICS-ANCHORED CALIBRATION \n");
        printf("========================================\n");

        float current_v = SCAN_V_START;
        uint32_t size = 1;
        float raw_in1, raw_in2;
        int sample_count = 0;

        float scan_v[CALIB_SAMPLES];
        float scan_in1[CALIB_SAMPLES];
        float scan_in2[CALIB_SAMPLES];

        while (current_v >= SCAN_V_END && sample_count < CALIB_SAMPLES) {
            rp_GenOffset(RP_CH_1, current_v);
            usleep(2000); 

            rp_AcqGetLatestDataV(RP_CH_1, &size, &raw_in1);
            rp_AcqGetLatestDataV(RP_CH_2, &size, &raw_in2);

            scan_v[sample_count] = current_v;
            scan_in1[sample_count] = raw_in1;
            scan_in2[sample_count] = raw_in2;

            if (raw_in1 > v_max_scan) {
                v_max_scan = raw_in1;
                v_at_max_power = current_v;
            }
            if (raw_in1 < v_min_scan) v_min_scan = raw_in1;
            if (raw_in2 > in2_max) in2_max = raw_in2;
            if (raw_in2 < in2_min) in2_min = raw_in2;

            sample_count++;
            current_v -= SCAN_STEP;
        }

        if (fabsf(in2_max - in2_min) < 1e-4f) in2_max = in2_min + 0.1f;
        if (fabsf(v_max_scan - v_min_scan) < 1e-4f) v_max_scan = v_min_scan + 0.1f;

        mkdir("rl_data", 0777);
        FILE *f_calib = fopen("rl_data/calib_scan.csv", "w");
        if (f_calib != NULL) {
            fprintf(f_calib, "Voltage_OUT1,Raw_IN1,Raw_IN2,Soft_Reward\n");
            for (int i = 0; i < sample_count; i++) {
                float linear_in1 = 2.0f * ((scan_in1[i] - v_min_scan) / (v_max_scan - v_min_scan)) - 1.0f;
                float soft_reward = tanhf(REWARD_SCALE * linear_in1);
                fprintf(f_calib, "%.6f,%.6f,%.6f,%.6f\n", scan_v[i], scan_in1[i], scan_in2[i], soft_reward);
            }
            fclose(f_calib);
            printf("[IO] Calibration data saved to rl_data/calib_scan.csv\n");
        }

        float linear_thresh = 2.0f * POWER_WINDOW - 1.0f;
        norm_reward_threshold = tanhf(REWARD_SCALE * linear_thresh);

        v_rl_min = v_at_max_power - 0.4f;
        v_rl_max = v_at_max_power + 0.3f;
        v_rl_start = v_rl_max;

        printf(" IN2 Transmission Bounds -> Max: %.4f V | Min: %.4f V\n", in2_max, in2_min);
        printf(" IN1 Comb Power Bounds -> Max: %.4f V | Min: %.4f V\n", v_max_scan, v_min_scan);
        printf(" Target Threshold (Normalized Tanh): %.4f\n", norm_reward_threshold);
        printf("========================================\n\n");

        rp_GenOffset(RP_CH_1, v_rl_start);
        usleep(50000);
    }

    void warm_start_policy_bias() {
        actor_weights[0] = 0.0f;
    }

    void update_state_vector(float raw_in1, float raw_in2, float last_action, bool comb_locked) {
        float norm_in2 = 2.0f * ((raw_in2 - in2_min) / (in2_max - in2_min)) - 1.0f;
        if (norm_in2 > 1.0f) norm_in2 = 1.0f;
        if (norm_in2 < -1.0f) norm_in2 = -1.0f;

        float delta_in2 = norm_in2 - prev_norm_in2;
        prev_norm_in2 = norm_in2;

        float linear_in1 = 2.0f * ((raw_in1 - v_min_scan) / (v_max_scan - v_min_scan)) - 1.0f;
        float soft_in1 = tanhf(REWARD_SCALE * linear_in1);

        float mode_val = comb_locked ? 1.0f : -1.0f;

        state_vector[0] = norm_in2;
        state_vector[1] = delta_in2;
        state_vector[2] = soft_in1;
        state_vector[3] = last_action;
        state_vector[4] = mode_val;
    }

    // ==========================================
    // GAE & NETWORK UPDATE LOGIC
    // ==========================================
    void process_gae_and_update(float bootstrap_value, int rollout_length) {
        float gae = 0.0f;
        
        for (int t = rollout_length - 1; t >= 0; t--) {
            float v_t = buf_values[t];
            float v_next = (t == rollout_length - 1) ? bootstrap_value : buf_values[t + 1];
            float delta = buf_rewards[t] + GAMMA * v_next - v_t;
            gae = delta + GAMMA * GAE_LAMBDA * gae;
            buf_advantages[t] = gae;
            buf_td_targets[t] = gae + v_t;
        }

        for (int i = 0; i <= RFF_DIM; i++) {
            critic_weights[i] *= WEIGHT_DECAY;
        }

        for (int t = 0; t < rollout_length; t++) {
            float adv = buf_advantages[t];
            float target = buf_td_targets[t];
            float noise = buf_noises[t];
            float* phi = buf_states[t];

            float v_pred = compute_state_value(phi);
            float critic_err = target - v_pred;
            
            critic_weights[0] += ALPHA_CRITIC * critic_err;
            for (int i = 0; i < RFF_DIM; i++) {
                critic_weights[i + 1] += ALPHA_CRITIC * critic_err * phi[i];
            }

            // Only update actor if we weren't in PID hold mode
            // noise == 0.0 indicates a PID action was taken
            if (noise != 0.0f) {
                actor_weights[0] += (ALPHA_ACTOR * adv * noise);
                for (int i = 0; i < RFF_DIM; i++) {
                    actor_weights[i + 1] += (ALPHA_ACTOR * adv * noise * phi[i]);
                }
            }
        }
    }

    // ==========================================
    // MAIN RL LOOP
    // ==========================================
    int main() {
        signal(SIGINT, handle_sigint);
        srand((unsigned int)time(NULL));

        if (rp_Init() != RP_OK) return 1;

        rp_GenReset();
        rp_GenWaveform(RP_CH_1, RP_WAVEFORM_DC);
        rp_GenOutEnable(RP_CH_1);
        rp_AcqReset();
        rp_AcqSetDecimation(RP_DEC_64);
        rp_AcqStart();

        init_rff();
        run_calibration_scan();
        warm_start_policy_bias();

        f_metrics = fopen("rl_data/rl_episode_metrics.csv", "w");
        if (f_metrics != NULL) {
            fprintf(f_metrics, "Episode,Step,Soft_Reward,Norm_IN2,Soft_IN1,OUT1_Voltage,Mode\n");
            fflush(f_metrics);
        }

        int episode = 1;

        while (1) {
            float current_out_v = v_rl_start;
            float last_delta_v = 0.0f;
            rp_GenOffset(RP_CH_1, current_out_v);
            usleep(50000);

            uint32_t size = 1;
            float raw_in1 = 0.0f, raw_in2 = 0.0f;
            rp_AcqGetLatestDataV(RP_CH_1, &size, &raw_in1);
            rp_AcqGetLatestDataV(RP_CH_2, &size, &raw_in2);

            int step = 0;
            bool episode_done = false;
            bool comb_locked = false;
            int steps_held = 0;
            
            // PID Variables
            float target_setpoint = 0.0f;
            float integral_sum = 0.0f;
            float prev_error = 0.0f;

            prev_norm_in2 = 2.0f * ((raw_in2 - in2_min) / (in2_max - in2_min)) - 1.0f;
            update_state_vector(raw_in1, raw_in2, 0.0f, comb_locked);

            // Infinite loop for continuous holding; episode_done breaks out only if lock drops or hunt times out
            while (!episode_done) {
                int t = 0;
                for (t = 0; t < ROLLOUT_STEPS; t++) {
                    
                    float current_phi[RFF_DIM];
                    compute_rff_features(current_phi);
                    for(int i = 0; i < RFF_DIM; i++) buf_states[t][i] = current_phi[i];
                    
                    buf_values[t] = compute_state_value(current_phi);

                    float delta_v = 0.0f;
                    float noise = 0.0f;

                    if (comb_locked) {
                        // --- CLASSICAL PID HOLD ---
                        float effective_max_delta = MAX_DELTA_V / 5.0f; 
                        float error = target_setpoint - raw_in1;
                        integral_sum += error;
                        
                        if (integral_sum > INTEGRAL_LIMIT) integral_sum = INTEGRAL_LIMIT;
                        if (integral_sum < -INTEGRAL_LIMIT) integral_sum = -INTEGRAL_LIMIT;
                        
                        float derivative = error - prev_error;
                        prev_error = error;
                        
                        float pid_adjustment = (PID_KP * error) + (PID_KI * integral_sum) + (PID_KD * derivative);
                        
                        delta_v = pid_adjustment;
                        if (delta_v > effective_max_delta) delta_v = effective_max_delta;
                        if (delta_v < -effective_max_delta) delta_v = -effective_max_delta;
                        
                        noise = 0.0f; // No noise, bypassing Actor network
                    } else {
                        // --- RL ACTOR HUNT ---
                        float raw_mu = actor_weights[0];
                        for (int i = 0; i < RFF_DIM; i++) {
                            raw_mu += actor_weights[i + 1] * current_phi[i];
                        }
                        if (raw_mu > 3.0f) raw_mu = 3.0f;
                        if (raw_mu < -3.0f) raw_mu = -3.0f;

                        noise = sample_gaussian();
                        delta_v = (MAX_DELTA_V * tanhf(raw_mu)) + (sigma * noise);
                        if (delta_v > MAX_DELTA_V) delta_v = MAX_DELTA_V;
                        if (delta_v < -MAX_DELTA_V) delta_v = -MAX_DELTA_V;
                    }

                    buf_noises[t] = noise;
                    buf_actions[t] = delta_v;
                    last_delta_v = delta_v;

                    current_out_v += delta_v;
                    if (current_out_v > v_rl_max) current_out_v = v_rl_max;
                    if (current_out_v < v_rl_min) current_out_v = v_rl_min;
                    rp_GenOffset(RP_CH_1, current_out_v);
                    
                    usleep(1000); 

                    rp_AcqGetLatestDataV(RP_CH_1, &size, &raw_in1);
                    rp_AcqGetLatestDataV(RP_CH_2, &size, &raw_in2);
                    update_state_vector(raw_in1, raw_in2, last_delta_v, comb_locked);

                    float soft_reward = state_vector[2];

                    if (!comb_locked) {
                        float transmission_guidance = -0.15f * state_vector[0]; 
                        soft_reward += transmission_guidance;
                        if (delta_v >= 0.0f) {
                            soft_reward -= 0.05f; 
                        } else {
                            soft_reward += 0.05f; 
                        }
                    } else {
                        soft_reward += 0.5f; 
                    }

                    buf_rewards[t] = soft_reward;

                    // DETECT COMB & TRANSITION TO PID
                    if (!comb_locked && state_vector[2] >= norm_reward_threshold) {
                        comb_locked = true;
                        printf("\n>>> COMB DETECTED! TRANSITIONING TO PID HOLD <<<\n\n");
                        
                        current_out_v += FEEDFORWARD_JUMP; 
                        rp_GenOffset(RP_CH_1, current_out_v);
                        usleep(2000); 
                        
                        rp_AcqGetLatestDataV(RP_CH_1, &size, &raw_in1);
                        rp_AcqGetLatestDataV(RP_CH_2, &size, &raw_in2);
                        update_state_vector(raw_in1, raw_in2, last_delta_v, comb_locked);
                        
                        // Initialize PID tracking
                        target_setpoint = raw_in1;
                        integral_sum = 0.0f;
                        prev_error = 0.0f;
                    }

                    // BAILOUT CONDITIONS
                    if (comb_locked) {
                        steps_held++;
                        if (state_vector[2] < -0.5f) { // Strict drop-out threshold
                            printf("[!] Comb collapsed. Ending episode to restart RL hunt...\n");
                            episode_done = true;
                            t++; 
                            break; 
                        }
                    } else {
                        // Hunt Mode timeout: If 5000 steps reached and comb is still not found
                        if (step >= MAX_EPISODE_STEPS) {
                            printf("[!] Max steps (%d) reached without finding comb. Restarting hunt...\n", MAX_EPISODE_STEPS);
                            episode_done = true;
                            t++;
                            break;
                        }
                    }

                    if (f_metrics != NULL && (step % 5 == 0)) {
                        int mode_flag = comb_locked ? 1 : 0;
                        fprintf(f_metrics, "%d,%d,%.6f,%.6f,%.6f,%.6f,%d\n",
                                episode, step, soft_reward, state_vector[0], state_vector[2], current_out_v, mode_flag);
                        fflush(f_metrics);
                    }
                    
                    step++;
                    if (sigma > MIN_SIGMA) sigma *= SIGMA_DECAY;
                }

                float bootstrap_value = 0.0f;
                if (!episode_done) {
                    float next_phi[RFF_DIM];
                    compute_rff_features(next_phi);
                    bootstrap_value = compute_state_value(next_phi);
                }
                
                process_gae_and_update(bootstrap_value, t);
                
                if (!episode_done) {
                    printf("Ep: %d | Step: %5d | Mode: %s | V_Out: %.4f | Reward: %6.3f | IN2_Norm: %6.3f\n",
                        episode, step, comb_locked ? "PID_HOLD" : "RL_HUNT", current_out_v, buf_rewards[t-1], state_vector[0]);
                }
            }

            printf("----------------------------------------------------\n");
            printf(" EPISODE %d COMPLETE | Status: %s | Held Steps: %d\n",
                episode, comb_locked ? "SUCCESS" : "FAIL (Timeout)", steps_held);
            printf("----------------------------------------------------\n\n");
            
            sigma = 0.05f; 
            episode++;
        }

        handle_sigint(0);
        return 0;
    }