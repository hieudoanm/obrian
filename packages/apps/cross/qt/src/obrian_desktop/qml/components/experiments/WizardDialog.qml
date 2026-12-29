import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import Qt.labs.platform as Labs
import ".."

// New-experiment wizard dialog — self-opens/closes on wizardChanged.
Dialog {
    id: wizard
    anchors.centerIn: parent
    modal: true
    standardButtons: Dialog.NoButton
    width: Math.min(560, wizard.parent ? wizard.parent.width - 60 : 500)
    padding: 18
    background: Rectangle {
        radius: 12
        color: theme.surface
        border.color: theme.border
    }
    header: Text {
        text: "New experiment"
        color: theme.text
        font.pixelSize: 16
        font.weight: Font.DemiBold
        padding: 4
    }
    contentItem: Flickable {
        contentHeight: wizardCol.implicitHeight
        clip: true
        ColumnLayout {
            id: wizardCol
            width: wizard.availableWidth
            spacing: 14

            // Recording
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 5
                Text { text: "Recording"; color: theme.text_muted; font.pixelSize: 12; font.weight: Font.DemiBold }
                ComboBox {
                    Layout.fillWidth: true
                    model: experimentsCtl.recOptions
                    textRole: "name"
                    valueRole: "id"
                    currentIndex: -1
                    onActivated: function(index) { experimentsCtl.setWizardRec(currentValue) }
                    contentItem: Text {
                        text: parent.displayText
                        color: parent.currentIndex >= 0 ? theme.text : theme.text_muted
                        font.pixelSize: 13
                        verticalAlignment: Text.AlignVCenter
                        leftPadding: 10
                    }
                    background: Rectangle {
                        radius: 7
                        color: theme.surface_alt
                        border.color: theme.border
                    }
                }
            }

            // Model
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 5
                Text { text: "Model (installed)"; color: theme.text_muted; font.pixelSize: 12; font.weight: Font.DemiBold }
                ComboBox {
                    Layout.fillWidth: true
                    model: experimentsCtl.modelOptions
                    textRole: "name"
                    valueRole: "id"
                    currentIndex: -1
                    onActivated: function(index) { experimentsCtl.setWizardModel(currentValue) }
                    contentItem: Text {
                        text: parent.displayText
                        color: parent.currentIndex >= 0 ? theme.text : theme.text_muted
                        font.pixelSize: 13
                        verticalAlignment: Text.AlignVCenter
                        leftPadding: 10
                    }
                    background: Rectangle {
                        radius: 7
                        color: theme.surface_alt
                        border.color: theme.border
                    }
                }
            }

            // Compatibility
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 5
                visible: experimentsCtl.wizardCompat !== "" || experimentsCtl.wizardProgress !== ""
                Text { text: "Compatibility"; color: theme.text_muted; font.pixelSize: 12; font.weight: Font.DemiBold }
                Text {
                    text: experimentsCtl.wizardProgress !== "" ? experimentsCtl.wizardProgress : experimentsCtl.wizardCompat
                    color: theme.text_secondary
                    font.pixelSize: 12
                    wrapMode: Text.WrapAnywhere
                    Layout.fillWidth: true
                }
            }

            // Effective model input (A4) — what the adapter will receive
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 5
                visible: experimentsCtl.wizardInputInfo && experimentsCtl.wizardInputInfo.schema === "obrian.model-input/1" && !experimentsCtl.wizardInputInfo.error
                Text { text: "Model input"; color: theme.text_muted; font.pixelSize: 12; font.weight: Font.DemiBold }
                Repeater {
                    model: {
                        var info = experimentsCtl.wizardInputInfo
                        var rec = info.source_recording || {}
                        var rows = []
                        if (rec.modality) rows.push("Modality: " + rec.modality)
                        if (rec.sampling_rate_hz) rows.push("Sampling rate: " + rec.sampling_rate_hz + " Hz")
                        if (rec.channel_names && rec.channel_names.length) rows.push("Channels: " + rec.channel_names.length)
                        if (rec.shape && rec.shape.length) rows.push("Shape: " + rec.shape.join(" × ") + "  " + (rec.dtype || ""))
                        var fp = rec.fingerprint || {}
                        if (fp.sha256) rows.push("Fingerprint: " + String(fp.sha256).slice(0, 16) + "…")
                        var pre = (info.adapter_contract && info.adapter_contract.preprocessing) || {}
                        if (pre.resampling) rows.push("Adapter resampling: " + pre.resampling)
                        if (pre.normalization) rows.push("Adapter normalization: " + pre.normalization)
                        if (pre.scaling) rows.push("Adapter scaling: " + pre.scaling)
                        var win = pre.window || {}
                        if (win.duration_seconds) rows.push("Adapter window: " + win.duration_seconds + " s")
                        var note = info.final_input && info.final_input.note
                        if (note) rows.push(note)
                        return rows
                    }
                    Text {
                        text: modelData
                        color: theme.text_secondary
                        font.pixelSize: 11
                        wrapMode: Text.WrapAnywhere
                        Layout.fillWidth: true
                    }
                }
            }

            // Device
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 5
                Text { text: "Device"; color: theme.text_muted; font.pixelSize: 12; font.weight: Font.DemiBold }
                ComboBox {
                    Layout.fillWidth: true
                    model: ["auto", "cpu", "mps", "cuda"]
                    currentIndex: Math.max(0, ["auto", "cpu", "mps", "cuda"].indexOf(experimentsCtl.wizardDevice))
                    onActivated: function(index) { experimentsCtl.setWizardDevice(currentText) }
                    contentItem: Text {
                        text: parent.displayText
                        color: theme.text
                        font.pixelSize: 13
                        verticalAlignment: Text.AlignVCenter
                        leftPadding: 10
                    }
                    background: Rectangle {
                        radius: 7
                        color: theme.surface_alt
                        border.color: theme.border
                    }
                }
            }

            // Output dir
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 5
                Text { text: "Output directory"; color: theme.text_muted; font.pixelSize: 12; font.weight: Font.DemiBold }
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 8
                    Input {
                        Layout.fillWidth: true
                        text: experimentsCtl.wizardOutput
                        onTextChanged: experimentsCtl.setWizardOutput(text)
                    }
                    AppButton {
                        text: "…"
                        kind: "ghost"
                        onClicked: outputDirDialog.open()
                    }
                }
            }

            // Buttons
            Row {
                Layout.alignment: Qt.AlignRight
                spacing: 8
                AppButton { text: "Cancel"; kind: "ghost"; enabled: !experimentsCtl.running; onClicked: experimentsCtl.closeWizard() }
                AppButton {
                    text: experimentsCtl.running ? "Running…" : "Run inference"
                    enabled: !experimentsCtl.running
                    onClicked: experimentsCtl.run()
                }
            }
        }
    }

    Labs.FolderDialog {
        id: outputDirDialog
        title: "Output directory"
        onAccepted: experimentsCtl.setWizardOutput(selectedFolder)
    }

    // Keep wizard open state in sync with controller
    Connections {
        target: experimentsCtl
        function onWizardChanged() {
            if (experimentsCtl.wizardVisible && !wizard.visible) wizard.open()
            if (!experimentsCtl.wizardVisible && wizard.visible) wizard.close()
        }
    }
}
