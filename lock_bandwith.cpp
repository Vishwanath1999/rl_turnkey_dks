

#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <math.h>
#include <signal.h>
#include "rp.h"

volatile sig_atomic_t keep_running = 1;
void sigint_handler(int sig) { keep_running = 0; }
                        


// 1. SAFETY SLEW RATE LIMITS
// ==========================================
const float DLC_GAIN = 80.0;           // Toptica DLC Pro Gain setting
const float MAX_PIEZO_STEP_V = 0.02;    // Maximum absolute voltage change on the piezo per step
const bool  HIGH_IMPEDANCE = false;     // True = DLC Pro 10kOhm input

float rp_max_step_limit = 0.0;         // Calculated dynamically at runtime

// The Calculator Function
float calculate_max_rp_step(float max_piezo_step, float dlc_gain, bool high_z) {
    float wire_limit = max_piezo_step / dlc_gain;
    return high_z ? (wire_limit / 2.0) : wire_limit;
}
// ==========================================
// SOLITON DETECTION PARAMETERS
// ==========================================

const float SCAN_STEP = 0.0001;        // piezo step per loop
const float POWER_WINDOW = 0.9;       // mW 

float v_max_scan = -10.0;
float v_min_scan =10.0;

float power_threshold = 0.0;
// -1 = calibration scan
//  0 = soliton search
//  1 = PI lock

int state = -1;

// ==========================================
// 2. TUNING PARAMETERS
// ==========================================
// Statistical Intelligence
const float ALPHA = 0.015;           // Memory size for the dynamic threshold

    // Feedforward & PI Controller
const float FEEDFORWARD_JUMP = +0.001; // Kick laser deeper into the step to cancel thermal momentum
const float Kp = 0.1;                  // Positive Kp for Red-shifting laser
const float Ki =0.0;
const float DT = 0.001;                // 1 kHz loop duration
const float INTEGRAL_LIMIT = 0.5;      // Anti-windup threshold


int main() {
    //FILE *logfile = fopen("data.txt", "w");
    FILE *logfile = fopen("data_bw.csv", "w");
    FILE *calibfile = fopen("calibration_bw.csv", "w");
    fprintf(calibfile, "piezo,v_raw,v_mean\n");
    // Register graceful shutdown
    signal(SIGINT, sigint_handler);
    
    if (logfile == NULL) {
        perror("Failed to open file");
        rp_Release();
        return 1;
    }
    fprintf(logfile,
        "time_ms,v_raw,target,error,integral,adjustment,piezo\n");
    // Initialize the safety limit dynamically!
    rp_max_step_limit = calculate_max_rp_step(MAX_PIEZO_STEP_V, DLC_GAIN, HIGH_IMPEDANCE);

    // Hardware Initialization
    if (rp_Init() != RP_OK) return 1;
    rp_GenReset();
    rp_GenWaveform(RP_CH_1, RP_WAVEFORM_DC);
    rp_GenOutEnable(RP_CH_1);
    rp_AcqReset();
    rp_AcqSetDecimation(RP_DEC_64);
    rp_AcqStart();

    float current_piezo_v = 1.0;

    // Read initial raw voltage 
    float v_raw; uint32_t size = 1;
    rp_AcqGetLatestDataV(RP_CH_1, &size, &v_raw);
    float v_old = v_raw;
    float v_mean_old = v_raw;

    float v_mean = 0.0;
    float target_setpoint = 0.0;
    float integral_sum = 0.0;

    int sample_counter = 0;
    float time_ms = 0.0f;
    const float DT_MS = DT * 1000.0f;
    printf("========================================\n");
    printf(" RAW DATA 6-SIGMA AUTOLOCKER\n");
    printf(" Max Slew Limit: +/- %.4f V per ms\n", rp_max_step_limit);
    printf("========================================\n");
    while (keep_running) {
        // Grab pure raw data (No smoothing filter)
        rp_AcqGetLatestDataV(RP_CH_1, &size, &v_raw);
        // STATE -1: CALIBRATION SCAN
        
        if(state == -1)
        {
            current_piezo_v -= SCAN_STEP;
            rp_GenOffset(RP_CH_1, current_piezo_v);
            usleep(1000);

            // Update transmission limits
            if(v_raw > v_max_scan)
                v_max_scan = v_raw;

            if(v_raw < v_min_scan)
                v_min_scan = v_raw;

            // Calculate smoothed transmission
            v_mean = ALPHA*v_raw + (1.0-ALPHA)*v_mean;
            fprintf(calibfile,
            "%.6f,%.6f,%.6f\n", current_piezo_v, v_raw, v_mean);

            v_mean_old = v_mean;
            printf("Calibration: Vpiezo %.5f Vraw %.5f\n",current_piezo_v, v_raw);

            // End calibration scan
            if(current_piezo_v <= -1.0)
            {
                
                power_threshold =v_min_scan + POWER_WINDOW*(v_max_scan-v_min_scan);
                printf("min = %.6f\n", v_min_scan);
                printf("max = %.6f\n", v_max_scan);
                printf("Power threshold = %.6f\n", power_threshold);

                // start soliton search
                state = 0;
                v_mean = v_raw;
                v_mean_old = v_raw;

                usleep(20000);
            }

        }
         // STATE 0: SOLITON SEARCH SCAN

        else if(state == 0)
        {
            current_piezo_v -= SCAN_STEP;
            if(current_piezo_v <= -1.0)
            {
                printf("No soliton step found. Restarting scan...\n");
                current_piezo_v = 1.0;
                rp_GenOffset(RP_CH_1,current_piezo_v);
                usleep(10000);
                continue;
            }

            rp_GenOffset(RP_CH_1,current_piezo_v);

            usleep(1000);
            // update moving averages

            v_mean = ALPHA*v_raw + (1.0-ALPHA)*v_mean;


            // Log data

           // fprintf(logfile, "%.6f, %.6f, %.6f\n",v_raw,v_mean,current_piezo_v);
            //fflush(logfile);
            // SOLITON DETECTOR


            bool correct_power_region =
                (v_raw > power_threshold);

            if( correct_power_region)
            {

                printf("\nSOLITON STEP FOUND\n");
                printf("Power %.5f\n",v_raw);
                // Feedforward jump
                current_piezo_v += FEEDFORWARD_JUMP;
                rp_GenOffset(RP_CH_1,
                            current_piezo_v);


                usleep(100000);
                target_setpoint=v_raw;
                integral_sum=0.0;
                state=1;

                printf("Entering PI lock\n");

            }


        }
        // STATE 1: THE PI HOLD
        else if (state == 1) {
            // Bailout condition (Soliton dropped)
            if (v_raw < v_min_scan+ 0.*(v_max_scan-v_min_scan)) {
                printf("[!] Collapse. Resetting sweep...\n");
                state = 0;
                current_piezo_v = 1.0;
                usleep(500000); // Wait 0.5s for cavity to cool before hunting again
                continue;
            }
            // PI Math
            float error = target_setpoint - v_raw;
            // put some prints here
            integral_sum += error * DT;

            // Anti-windup
            if (integral_sum > INTEGRAL_LIMIT)
                integral_sum = INTEGRAL_LIMIT;

            if (integral_sum < -INTEGRAL_LIMIT)
                integral_sum = -INTEGRAL_LIMIT;

            // Controller output before limiting
            float requested_adjustment =
                    (Kp * error) + (Ki * integral_sum);

            float raw_adjustment = requested_adjustment;

            // THE DYNAMIC SLEW RATE LIMITER
            if (raw_adjustment > rp_max_step_limit) raw_adjustment = rp_max_step_limit;
            if (raw_adjustment < -rp_max_step_limit) raw_adjustment = -rp_max_step_limit;

            current_piezo_v += raw_adjustment;

            // Hardware Absolute Limits
            if (current_piezo_v > 1.0) current_piezo_v = 1.0;
            if (current_piezo_v < -1.0) current_piezo_v = -1.0;

            rp_GenOffset(RP_CH_1, current_piezo_v);
            fprintf(logfile,
            "%.3f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
            time_ms,
            v_raw,
            target_setpoint,
            error,
            integral_sum,
            requested_adjustment,
            raw_adjustment,
            current_piezo_v);
            fflush(logfile);

            time_ms += DT_MS;
            usleep(1000); // Strict 1 kHz loop restraint
        }
        v_old = v_raw;
        v_mean_old = v_mean;
    }
     // ==========================================
    // 4. CLEAN SHUTDOWN
    // ==========================================
    printf("\nShutting down safely...\n");
    rp_GenOffset(RP_CH_1, 0.0);
    usleep(50000); // Give the mechanical piezo 50ms to settle to baseline
    rp_GenOutDisable(RP_CH_1);
    rp_Release();
    fclose(calibfile);
    fclose(logfile);
    return 0;
}
