"""
warning_controller.py

Jetson Orin Nano <-> ESP32 warning interface.

Public functions for the AI application:

    mild()
    severe()
    stop()

The physical STOP button is connected to the ESP32.

When the physical STOP button is pressed:
    ESP32 stops the warning
    ESP32 sends STOP feedback to Jetson
    Jetson blocks new MILD/SEVERE commands for 2 seconds
"""

import time
import threading

import Jetson.GPIO as GPIO


# ============================================================
# GPIO CONFIGURATION
# ============================================================

GPIO.setmode(GPIO.BOARD)

# Jetson physical header pins

MILD_PIN = 7
SEVERE_PIN = 15
STOP_COMMAND_PIN = 33

# Feedback FROM ESP32
STOP_FEEDBACK_PIN = 31


# ============================================================
# TIMING
# ============================================================

# Pulse sent from Jetson -> ESP32
PULSE_TIME = 0.1

# Lockout after PHYSICAL stop button
STOP_LOCKOUT = 2.0


# ============================================================
# INTERNAL STATE
# ============================================================

lockout_until = 0.0
stopped_event = False

state_lock = threading.Lock()


# ============================================================
# GPIO SETUP
# ============================================================

GPIO.setup(
    MILD_PIN,
    GPIO.OUT,
    initial=GPIO.LOW
)

GPIO.setup(
    SEVERE_PIN,
    GPIO.OUT,
    initial=GPIO.LOW
)

GPIO.setup(
    STOP_COMMAND_PIN,
    GPIO.OUT,
    initial=GPIO.LOW
)

GPIO.setup(
    STOP_FEEDBACK_PIN,
    GPIO.IN
)


# ============================================================
# INTERNAL FUNCTIONS
# ============================================================

def _locked_out():

    with state_lock:
        return time.monotonic() < lockout_until


def _send_pulse(pin):

    GPIO.output(pin, GPIO.HIGH)

    time.sleep(PULSE_TIME)

    GPIO.output(pin, GPIO.LOW)


def _stop_callback(channel):

    global lockout_until
    global stopped_event

    with state_lock:

        lockout_until = (
            time.monotonic() + STOP_LOCKOUT
        )

        stopped_event = True

    print(
        "Physical STOP received from ESP32 - "
        "warnings blocked for 2 seconds."
    )


# ============================================================
# STOP FEEDBACK DETECTION
# ============================================================

GPIO.add_event_detect(
    STOP_FEEDBACK_PIN,
    GPIO.RISING,
    callback=_stop_callback,
    bouncetime=100
)


# ============================================================
# PUBLIC API
# ============================================================

def mild():

    if _locked_out():

        print(
            "MILD ignored - "
            "physical STOP lockout active."
        )

        return False

    print("Sending MILD command...")

    _send_pulse(MILD_PIN)

    print("MILD command sent.")

    return True


def severe():

    if _locked_out():

        print(
            "SEVERE ignored - "
            "physical STOP lockout active."
        )

        return False

    print("Sending SEVERE command...")

    _send_pulse(SEVERE_PIN)

    print("SEVERE command sent.")

    return True


def stop():

    print("Sending STOP command...")

    _send_pulse(STOP_COMMAND_PIN)

    print("STOP command sent.")

    return True


def was_stopped():

    global stopped_event

    with state_lock:

        if stopped_event:

            stopped_event = False

            return True

    return False


def lockout_active():

    return _locked_out()


def cleanup():

    GPIO.output(MILD_PIN, GPIO.LOW)
    GPIO.output(SEVERE_PIN, GPIO.LOW)
    GPIO.output(STOP_COMMAND_PIN, GPIO.LOW)

    GPIO.cleanup()