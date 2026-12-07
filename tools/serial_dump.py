import sys, time, serial
port = sys.argv[1] if len(sys.argv) > 1 else "COM13"
secs = float(sys.argv[2]) if len(sys.argv) > 2 else 25
ser = serial.Serial(port, 115200, timeout=0.2)
end = time.time() + secs
while time.time() < end:
    data = ser.read(4096)
    if data:
        sys.stdout.write(data.decode("utf-8", "replace"))
        sys.stdout.flush()
ser.close()
