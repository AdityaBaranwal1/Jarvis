import React, { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { commands, type AudioDevice, type CaptureSource } from "@/bindings";
import { useSettings } from "../../hooks/useSettings";
import { Dropdown } from "../ui/Dropdown";
import { SettingContainer } from "../ui/SettingContainer";
import { ToggleSwitch } from "../ui/ToggleSwitch";

interface CaptureSourceSelectorProps {
  descriptionMode?: "inline" | "tooltip";
  grouped?: boolean;
}

const SOURCES: CaptureSource[] = ["microphone", "system", "mixed"];
const DEFAULT_DEVICE = "default";

/** Which control a failed change came from (its error shows under it). */
type Control = "captureSource" | "systemAudioDevice";

/**
 * Jarvis: what a recording captures (microphone, the PC's own audio, or both,
 * each transcribed on its own) and, for the latter two, which output device
 * to record; in Mixed mode, whether the speakers are labelled. A source or
 * device change is refused while recording and rolled back if the device
 * can't be opened; the error shows under the control and the shown state is
 * re-read from the app.
 */
export const CaptureSourceSelector: React.FC<CaptureSourceSelectorProps> =
  React.memo(({ descriptionMode = "tooltip", grouped = false }) => {
    const { t } = useTranslation();
    const { getSetting, updateSetting, isUpdating } = useSettings();
    const speakerLabels = getSetting("mixed_speaker_labels") ?? true;
    const [source, setSource] = useState<CaptureSource>("microphone");
    const [systemDevice, setSystemDevice] = useState<string>(DEFAULT_DEVICE);
    const [systemDevices, setSystemDevices] = useState<AudioDevice[]>([]);
    const [devicesLoaded, setDevicesLoaded] = useState(false);
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState<{
      control: Control;
      message: string;
    } | null>(null);

    const loadSelection = useCallback(async () => {
      const [src, dev] = await Promise.all([
        commands.getCaptureSource(),
        commands.getSelectedSystemAudioDevice(),
      ]);
      if (src.status === "ok") setSource(src.data);
      if (dev.status === "ok") setSystemDevice(dev.data);
    }, []);

    const loadDevices = useCallback(async () => {
      const devices = await commands.getAvailableSystemAudioDevices();
      if (devices.status === "ok") {
        setSystemDevices(devices.data);
      } else {
        console.error("Failed to list system audio devices:", devices.error);
      }
      setDevicesLoaded(true);
    }, []);

    useEffect(() => {
      loadSelection();
      loadDevices();
    }, [loadSelection, loadDevices]);

    const apply = async (
      control: Control,
      change: () => Promise<
        { status: "ok" } | { status: "error"; error: string }
      >,
    ) => {
      setBusy(true);
      setError(null);
      try {
        const result = await change();
        if (result.status === "error") {
          setError({
            control,
            message: t(`settings.sound.${control}.error`, {
              error: result.error,
            }),
          });
        }
      } finally {
        // Show what the app actually uses now (a refused or failed change
        // leaves the previous selection in place).
        await loadSelection();
        setBusy(false);
      }
    };

    const handleSourceChange = (next: string) =>
      apply("captureSource", () =>
        commands.setCaptureSource(next as CaptureSource),
      );

    const handleSystemDeviceChange = (next: string) =>
      apply("systemAudioDevice", () =>
        commands.setSelectedSystemAudioDevice(next),
      );

    const errorFor = (control: Control) =>
      error?.control === control && (
        <p className="text-error text-sm max-w-xs text-end">{error.message}</p>
      );

    const showSystemPicker = source === "system" || source === "mixed";

    return (
      <>
        <SettingContainer
          title={t("settings.sound.captureSource.title")}
          description={t("settings.sound.captureSource.description")}
          descriptionMode={descriptionMode}
          grouped={grouped}
        >
          <div className="flex flex-col items-end gap-1">
            <Dropdown
              options={SOURCES.map((value) => ({
                value,
                label: t(`settings.sound.captureSource.options.${value}`),
              }))}
              selectedValue={source}
              onSelect={handleSourceChange}
              disabled={busy}
              placeholder={t("settings.sound.captureSource.placeholder")}
            />
            {errorFor("captureSource")}
          </div>
        </SettingContainer>

        {showSystemPicker && (
          <SettingContainer
            title={t("settings.sound.systemAudioDevice.title")}
            description={t("settings.sound.systemAudioDevice.description")}
            descriptionMode={descriptionMode}
            grouped={grouped}
          >
            <div className="flex flex-col items-end gap-1">
              <Dropdown
                options={
                  systemDevices.length > 0
                    ? systemDevices.map((d) => ({
                        // The app stores "default" for the default output.
                        value: d.is_default ? DEFAULT_DEVICE : d.name,
                        label: d.is_default
                          ? t("settings.sound.systemAudioDevice.default")
                          : d.name,
                      }))
                    : // Listing failed or found nothing: Default still works,
                      // and opening the picker lists the devices again.
                      [
                        {
                          value: DEFAULT_DEVICE,
                          label: t("settings.sound.systemAudioDevice.default"),
                        },
                      ]
                }
                selectedValue={systemDevice}
                onSelect={handleSystemDeviceChange}
                disabled={busy}
                onOpen={loadDevices}
                placeholder={
                  devicesLoaded
                    ? t("settings.sound.systemAudioDevice.placeholder")
                    : t("settings.sound.systemAudioDevice.loading")
                }
              />
              {errorFor("systemAudioDevice")}
            </div>
          </SettingContainer>
        )}

        {source === "mixed" && (
          <ToggleSwitch
            checked={speakerLabels}
            onChange={(enabled) =>
              updateSetting("mixed_speaker_labels", enabled)
            }
            isUpdating={isUpdating("mixed_speaker_labels")}
            label={t("settings.sound.speakerLabels.label")}
            description={t("settings.sound.speakerLabels.description")}
            descriptionMode={descriptionMode}
            grouped={grouped}
          />
        )}
      </>
    );
  });
