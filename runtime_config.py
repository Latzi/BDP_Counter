import json
import os


class RuntimeConfig:
    def __init__(self, config_file='./runtime_config.json'):
        self.config_file = config_file

        # Load configuration from the JSON file
        if os.path.exists(config_file):
            try:
                with open(config_file, 'r') as file:
                    self.config = json.load(file)
            except json.JSONDecodeError:
                raise ValueError(f"Invalid JSON format in '{config_file}'.")
        else:
            self.config = {}

        # Set attributes dynamically based on JSON keys
        for key, value in self.config.items():
            setattr(self, key, value)

    def get(self, key, default=None):
        """Retrieve a configuration value with an optional default."""
        return self.config.get(key, default)

    def set(self, key, value):
        """Set a configuration parameter and update the JSON file."""
        self.config[key] = value
        setattr(self, key, value)
        self._save()

    def update(self, new_data: dict):
        """Update multiple configuration parameters and save to file."""
        self.config.update(new_data)
        for key, value in new_data.items():
            setattr(self, key, value)
        self._save()

    def _save(self):
        """Save the current config to the JSON file."""
        with open(self.config_file, 'w') as file:
            json.dump(self.config, file, indent=4)


# Example usage
if __name__ == "__main__":
    config = RuntimeConfig()

    # Print existing value
    print(f"PLC IP Address: {config.get('PLC_IP_ADDRESS')}")

    # Update or add a new config value
    config.set("NEW_PARAMETER", "NewValue")
    config.update({"DEBUG": False, "NEW_FLAG": True})

    # Print updated value
    print(f"New Parameter: {config.NEW_PARAMETER}")
