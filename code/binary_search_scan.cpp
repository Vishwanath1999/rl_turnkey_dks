#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <math.h>
#include <stdbool.h>
#include <signal.h>
#include <time.h>
#include <sys/stat.h>
#include <sys/types.h>
#include "rp.h"

// ==========================================
// EVENT CODE DICTIONARY
// ==========================================
//  0 : Normal Step
//  1 : COMB FOUND (Triggered 90% threshold, switching to hold)
// -1 : SWEEP FAILED (Missed comb entirely)
// -2 : HOLD DROPPED (Lost the comb before 10 seconds)
//  2 : TRIAL SUCCESS (Successfully held the comb for the full 10 seconds)
// ==========================================

// ==========================================
// EXPERIMENT CONFIGURATION
// ==========================================
#define TEST_TRIALS 100        // Number of evaluation trials after convergence
#define TARGET_HOLD_MS 10000   // 10 seconds in milliseconds
#define MAX_HUNT_FAILS 3       // Auto-recalibrate if missed 3 times in a row

#define SCAN_V_START 1.0f 
#define SCAN_V_END -1.0f 
#define CALIB_STEP 0.001f 
#define CALIB_SAMPLES 5000 
#define FEEDFORWARD_JUMP 0.00f 

// Binary Search Bounds
#define RL_DELAY_US 1000      
#define MAX_DELTA_V 0.0015f   
#define MIN_DELTA_V 0.0001f   
#define CONVERGENCE_TOLERANCE 0.00005f 
#define THRESHOLD_RATIO 0.90f  

// PID Constants
#define PID_KP -0.06f
#define PID_KI 0.00f
#define PID_KD 0.00f
#define INTEGRAL_LIMIT 0.5f

// ==========================================
// GLOBALS & LOGGING
// ==========================================
FILE *f_log = NULL;

float v_max_scan = -10.0f;
float v_min_scan = 10.0f;
float baseline_amplitude = 0.0f; 
float absolute_threshold = 0.0f;

float v_rl_min = -0.7f;
float v_rl_max = 0.5f;
float v_rl_start = 0.5f;

// High-precision time helper
long long get_time_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)(ts.tv_sec * 1000) + (ts.tv_nsec / 1000000);
}

void handle_sigint(int sig) {
    printf("\n[!] Test aborted. Closing log and cleaning up...\n");
    if (f_log != NULL) {
        fflush(f_log);
        fclose(f_log);
    }
    rp_GenOffset(RP_CH_1, 0.0f);
    rp_GenOutDisable(RP_CH_1);
    rp_Release();
    exit(0);
}

// ==========================================
// BASELINE CALIBRATION (Failsafe)
// ==========================================
void run_baseline_calibration() {
    printf("\n[CALIBRATION] Scanning bounds to map absolute resonance peak...\n");
    float current_v = SCAN_V_START;
    uint32_t size = 1;
    float raw_in1;
    int sample_count = 0;
    float v_at_max_power = 0.0f;
    
    v_max_scan = -10.0f;
    v_min_scan = 10.0f;

    while (current_v >= SCAN_V_END && sample_count < CALIB_SAMPLES) {
        rp_GenOffset(RP_CH_1, current_v);
        usleep(2000); 
        rp_AcqGetLatestDataV(RP_CH_1, &size, &raw_in1);

        if (raw_in1 > v_max_scan) {
            v_max_scan = raw_in1;
            v_at_max_power = current_v; 
        }
        if (raw_in1 < v_min_scan) v_min_scan = raw_in1;

        sample_count++;
        current_v -= CALIB_STEP;
    }

    baseline_amplitude = v_max_scan - v_min_scan;
    absolute_threshold = v_min_scan + (THRESHOLD_RATIO * baseline_amplitude);

    v_rl_max = v_at_max_power + 0.3f;
    v_rl_min = v_at_max_power - 0.4f;
    if (v_rl_max > SCAN_V_START) v_rl_max = SCAN_V_START;
    if (v_rl_min < SCAN_V_END) v_rl_min = SCAN_V_END;
    v_rl_start = v_rl_max;

    printf("[CALIBRATION] Complete. Peak at %.4f V | 90%% Threshold: %.4f V\n\n", v_at_max_power, absolute_threshold);
}

// ==========================================
// MAIN LOOP: BINARY SEARCH -> SUCCESS EVALUATION
// ==========================================
int main() {
    signal(SIGINT, handle_sigint);

    if (rp_Init() != RP_OK) return 1;

    rp_GenReset();
    rp_GenWaveform(RP_CH_1, RP_WAVEFORM_DC);
    rp_GenOutEnable(RP_CH_1);
    rp_AcqReset();
    rp_AcqSetDecimation(RP_DEC_64);
    rp_AcqStart();

    run_baseline_calibration();
    
    mkdir("rl_data", 0777);
    f_log = fopen("rl_data/binary_search_traintest_data.csv", "w");
    if (f_log != NULL) {
        fprintf(f_log, "# METADATA: EVENT CODE MEANINGS\n");
        fprintf(f_log, "#  0 : Normal Step\n");
        fprintf(f_log, "#  1 : COMB FOUND (Triggered 90%% threshold, switching to hold)\n");
        fprintf(f_log, "# -1 : SWEEP FAILED (Missed comb entirely)\n");
        fprintf(f_log, "# -2 : HOLD DROPPED (Lost the comb before 10 seconds)\n");
        fprintf(f_log, "#  2 : TRIAL SUCCESS (Successfully held the comb for the full 10 seconds)\n");
        fprintf(f_log, "# --------------------------------------------------------\n");
        fprintf(f_log, "Phase,Trial,Step,Time_ms,Mode,Sweep_Step_V,Voltage_OUT1,Raw_IN1,Raw_IN2,Event_Code\n");
        fflush(f_log);
    }
    
    // Binary Search Variables
    float search_low = MIN_DELTA_V;
    float search_high = MAX_DELTA_V;
    float current_sweep_step = MIN_DELTA_V; 
    float optimal_trained_step = MIN_DELTA_V;
    
    bool is_training = true;
    int trial = 1;
    int test_trials_completed = 0;
    int successful_test_trials = 0;
    int consecutive_hunt_fails = 0;
    
    long long program_start_ms = get_time_ms();

    printf("========================================\n");
    printf(" PHASE 1: BINARY SEARCH TRAINING \n");
    printf("========================================\n");

    while (test_trials_completed < TEST_TRIALS) {
        
        // ------------------------------------------
        // 1. CALCULATE NEXT STEP SIZE
        // ------------------------------------------
        if (is_training) {
            current_sweep_step = search_low + (search_high - search_low) / 2.0f;
            printf("\n--- TRAIN TRIAL %d | Testing Slope: %.6f V ---\n", trial, current_sweep_step);
            printf(" Bracket: [Low: %.6f, High: %.6f]\n", search_low, search_high);
        } else {
            current_sweep_step = optimal_trained_step;
            printf("\n--- TEST TRIAL %d/%d | Locked Slope: %.6f V ---\n", 
                   test_trials_completed + 1, TEST_TRIALS, current_sweep_step);
        }
        
        int phase_id = is_training ? 0 : 1;
        float current_out_v = v_rl_start;
        rp_GenOffset(RP_CH_1, current_out_v);
        usleep(50000); 

        uint32_t size = 1;
        float raw_in1 = 0.0f, raw_in2 = 0.0f;
        
        bool comb_found = false;
        bool trial_success = false;
        float trigger_voltage = 0.0f;
        int ep_step = 0;

        // ------------------------------------------
        // 2. HUNT PHASE
        // ------------------------------------------
        while (current_out_v >= v_rl_min && ep_step < CALIB_SAMPLES) {
            current_out_v -= current_sweep_step;
            rp_GenOffset(RP_CH_1, current_out_v);
            usleep(RL_DELAY_US);
            
            rp_AcqGetLatestDataV(RP_CH_1, &size, &raw_in1);
            rp_AcqGetLatestDataV(RP_CH_2, &size, &raw_in2);
            long long timestamp = get_time_ms() - program_start_ms;
            
            if (raw_in1 >= absolute_threshold) {
                comb_found = true;
                trigger_voltage = current_out_v;
                if (f_log) fprintf(f_log, "%d,%d,%d,%lld,0,%.6f,%.6f,%.6f,%.6f,1\n", 
                                   phase_id, trial, ep_step, timestamp, current_sweep_step, current_out_v, raw_in1, raw_in2);
                ep_step++;
                break;
            } else {
                if (f_log) fprintf(f_log, "%d,%d,%d,%lld,0,%.6f,%.6f,%.6f,%.6f,0\n", 
                                   phase_id, trial, ep_step, timestamp, current_sweep_step, current_out_v, raw_in1, raw_in2);
            }
            ep_step++;
        }

        // ------------------------------------------
        // 3. TIMED HOLD PHASE
        // ------------------------------------------
        if (comb_found) {
            printf("[>>>] Comb found at %.4f V. Starting 10s PID hold...\n", current_out_v);
            
            current_out_v += FEEDFORWARD_JUMP;
            rp_GenOffset(RP_CH_1, current_out_v);
            usleep(2000);
            
            rp_AcqGetLatestDataV(RP_CH_1, &size, &raw_in1);
            rp_AcqGetLatestDataV(RP_CH_2, &size, &raw_in2);
            
            float target_setpoint = raw_in1;
            float integral_sum = 0.0f;
            float prev_error = 0.0f;
            float drop_threshold = v_min_scan + (0.30f * baseline_amplitude);
            long long hold_start_ms = get_time_ms();

            while (1) {
                float error = target_setpoint - raw_in1;
                integral_sum += error;
                if (integral_sum > INTEGRAL_LIMIT) integral_sum = INTEGRAL_LIMIT;
                if (integral_sum < -INTEGRAL_LIMIT) integral_sum = -INTEGRAL_LIMIT;
                
                float derivative = error - prev_error;
                prev_error = error;
                float delta_v = (PID_KP * error) + (PID_KI * integral_sum) + (PID_KD * derivative);
                
                float effective_max_delta = MAX_DELTA_V / 5.0f; 
                if (delta_v > effective_max_delta) delta_v = effective_max_delta;
                if (delta_v < -effective_max_delta) delta_v = -effective_max_delta;

                current_out_v += delta_v;
                if (current_out_v > v_rl_max) current_out_v = v_rl_max;
                if (current_out_v < v_rl_min) current_out_v = v_rl_min;
                
                rp_GenOffset(RP_CH_1, current_out_v);
                usleep(RL_DELAY_US);
                
                rp_AcqGetLatestDataV(RP_CH_1, &size, &raw_in1);
                rp_AcqGetLatestDataV(RP_CH_2, &size, &raw_in2);
                
                long long current_time_ms = get_time_ms();
                long long timestamp = current_time_ms - program_start_ms;
                long long hold_elapsed_ms = current_time_ms - hold_start_ms;

                if (hold_elapsed_ms >= TARGET_HOLD_MS) {
                    trial_success = true;
                    if (f_log) fprintf(f_log, "%d,%d,%d,%lld,1,%.6f,%.6f,%.6f,%.6f,2\n", 
                                       phase_id, trial, ep_step, timestamp, current_sweep_step, current_out_v, raw_in1, raw_in2);
                    printf("[PASS] Trial %d: Comb held successfully for 10 seconds.\n", trial);
                    break;
                }
                
                if (raw_in1 < drop_threshold) {
                    trial_success = false;
                    if (f_log) fprintf(f_log, "%d,%d,%d,%lld,1,%.6f,%.6f,%.6f,%.6f,-2\n", 
                                       phase_id, trial, ep_step, timestamp, current_sweep_step, current_out_v, raw_in1, raw_in2);
                    printf("[FAIL] Trial %d: Comb dropped after %.3f seconds.\n", trial, hold_elapsed_ms / 1000.0f);
                    break;
                }
                
                if (f_log) fprintf(f_log, "%d,%d,%d,%lld,1,%.6f,%.6f,%.6f,%.6f,0\n", 
                                   phase_id, trial, ep_step, timestamp, current_sweep_step, current_out_v, raw_in1, raw_in2);
                ep_step++;
            }
        } else {
            long long timestamp = get_time_ms() - program_start_ms;
            if (f_log) fprintf(f_log, "%d,%d,%d,%lld,0,%.6f,%.6f,%.6f,%.6f,-1\n", 
                               phase_id, trial, ep_step, timestamp, current_sweep_step, current_out_v, raw_in1, raw_in2);
            printf("[FAIL] Trial %d: Sweep missed comb entirely.\n", trial);
        }

        if (f_log) fflush(f_log);

        // ------------------------------------------
        // 4. BINARY SEARCH UPDATES & DRIFT COMP.
        // ------------------------------------------
        if (is_training) {
            if (trial_success) {
                search_low = current_sweep_step; // Speed was safe, test upper half
                optimal_trained_step = current_sweep_step; // Store as the best known safe speed
            } else {
                search_high = current_sweep_step; // Speed was too fast, test lower half
            }

            // Check if brackets have converged
            if ((search_high - search_low) <= CONVERGENCE_TOLERANCE) {
                printf("\n>>> BINARY SEARCH CONVERGED! <<<\n");
                printf(">>> Optimal Sweep Step Locked at: %.6f V <<<\n", optimal_trained_step);
                
                is_training = false;
                printf("\n========================================\n");
                printf(" PHASE 2: SUCCESS EVALUATION (%d Trials)\n", TEST_TRIALS);
                printf("========================================\n");
            }
        } else {
            test_trials_completed++;
            if (trial_success) successful_test_trials++;
        }

        // Continual Drift Compensation (Active in both Train and Test phases)
        if (trial_success) {
            v_rl_max = trigger_voltage + 0.3f;
            v_rl_min = trigger_voltage - 0.4f;
            if (v_rl_max > SCAN_V_START) v_rl_max = SCAN_V_START;
            if (v_rl_min < SCAN_V_END) v_rl_min = SCAN_V_END;
            v_rl_start = v_rl_max;
            consecutive_hunt_fails = 0;
        } else if (!comb_found) {
            consecutive_hunt_fails++;
            if (consecutive_hunt_fails >= MAX_HUNT_FAILS) {
                printf("[!] Comb missed 3 times. Thermal drift suspected. Recalibrating...\n");
                run_baseline_calibration(); 
                consecutive_hunt_fails = 0;
            }
        }

        trial++;
    }

    // ------------------------------------------
    // SUMMARY REPORT
    // ------------------------------------------
    printf("\n========================================\n");
    printf(" EXPERIMENT COMPLETE\n");
    printf(" Training Completed in %d trials.\n", trial - TEST_TRIALS - 1);
    printf(" Locked Optimal Step Size: %.6f V\n", optimal_trained_step);
    printf(" \n");
    printf(" Phase 2 Results:\n");
    printf(" Total Test Trials: %d\n", TEST_TRIALS);
    printf(" Strict 10s Success Rate: %.2f%%\n", ((float)successful_test_trials / TEST_TRIALS) * 100.0f);
    printf(" \n");
    printf(" Log saved to: rl_data/binary_search_traintest_data.csv\n");
    printf("========================================\n\n");

    if (f_log != NULL) fclose(f_log);
    rp_GenOffset(RP_CH_1, 0.0f);
    rp_GenOutDisable(RP_CH_1);
    rp_Release();
    return 0;
}