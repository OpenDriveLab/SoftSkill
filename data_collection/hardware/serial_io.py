class SerialSender:
    def __init__(self, port, baudrate):
        import serial

        self.serial = serial.Serial(
            port=port,
            baudrate=baudrate,
            bytesize=8,
            parity="N",
            stopbits=1,
            timeout=0.5,
        )

    def send_data(self, data):
        if not data.endswith("\r\n"):
            data += "\r\n"
        self.serial.write(data.encode())
        self.serial.flush()
        return True

    def close(self):
        self.serial.close()


class DryRunSender:
    def __init__(self):
        self.last_message = None

    def send_data(self, data):
        self.last_message = data
        return True

    def close(self):
        pass
