import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tools import chat_esp32


class ChatSerialPortTests(unittest.TestCase):
    def setUp(self):
        self.client = chat_esp32.app.test_client()
        self.device = SimpleNamespace(
            port="COM13",
            select_port=unittest.mock.Mock(),
            status=lambda: {"porta": "COM13", "conectado": True},
        )
        self.original_device = chat_esp32.STATE["device"]
        chat_esp32.STATE["device"] = self.device

    def tearDown(self):
        chat_esp32.STATE["device"] = self.original_device

    @patch.object(chat_esp32.Device, "ensure")
    def test_selecting_a_different_port_reopens_the_device(self, ensure):
        device = chat_esp32.Device("COM13")
        previous_serial = SimpleNamespace(is_open=True, close=lambda: None)
        device.ser = previous_serial

        device.select_port("COM4")

        self.assertEqual(device.port, "COM4")
        self.assertIsNone(device.ser)
        ensure.assert_called_once_with()

    @patch.object(chat_esp32.list_ports, "comports")
    def test_lists_available_ports_and_current_selection(self, comports):
        comports.return_value = [
            SimpleNamespace(device="COM13", description="ESP32 USB"),
            SimpleNamespace(device="COM4", description="USB Serial"),
        ]

        response = self.client.get("/api/ports")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {
            "portas": [
                {"device": "COM13", "description": "ESP32 USB"},
                {"device": "COM4", "description": "USB Serial"},
            ],
            "selecionada": "COM13",
        })

    @patch.object(chat_esp32.list_ports, "comports")
    def test_connects_only_to_an_available_port(self, comports):
        comports.return_value = [SimpleNamespace(device="COM4", description="USB Serial")]

        response = self.client.post("/api/port", json={"port": "COM4"})
        self.assertEqual(response.status_code, 200)
        self.device.select_port.assert_called_once_with("COM4")

        self.device.select_port.reset_mock()
        response = self.client.post("/api/port", json={"port": "COM8"})
        self.assertEqual(response.status_code, 400)
        self.device.select_port.assert_not_called()


if __name__ == "__main__":
    unittest.main()
