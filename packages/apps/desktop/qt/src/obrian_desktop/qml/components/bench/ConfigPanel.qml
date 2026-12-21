import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../../components"

// Left rail — device + run config, run/cancel, run metadata (fair input).
Card {
    id: card
    Layout.fillWidth: true
    implicitHeight: col.implicitHeight + 24

    ColumnLayout {
        id: col
        anchors.fill: parent
        anchors.margins: 12
        spacing: 10

        Text {
            text: "Run config"
            color: theme.text
            font.pixelSize: 13
            font.weight: Font.Bold
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 2
                Text { text: "Device"; color: theme.text_secondary; font.pixelSize: 11 }
                OptionCombo {
                    Layout.fillWidth: true
                    model: ["auto", "cpu", "mps", "cuda"]
                    currentIndex: Math.max(0, ["auto", "cpu", "mps", "cuda"].indexOf(benchCtl.device))
                    onActivated: function(i) {
                        benchCtl.setDevice(["auto", "cpu", "mps", "cuda"][i])
                    }
                }
            }
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 2
                Text { text: "Warmup"; color: theme.text_secondary; font.pixelSize: 11 }
                SpinBox {
                    from: 0; to: 10
                    value: benchCtl.warmupRuns
                    onValueModified: benchCtl.setWarmupRuns(value)
                }
            }
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 2
                Text { text: "Measured"; color: theme.text_secondary; font.pixelSize: 11 }
                SpinBox {
                    from: 1; to: 20
                    value: benchCtl.measuredRuns
                    onValueModified: benchCtl.setMeasuredRuns(value)
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            AppButton {
                Layout.fillWidth: true
                text: benchCtl.busy ? "Running…" : "Run benchmark"
                enabled: benchCtl.selectedCount > 0 && !benchCtl.busy
                onClicked: benchCtl.run()
            }
            AppButton {
                text: "Cancel"
                kind: "ghost"
                visible: benchCtl.busy
                onClicked: benchCtl.cancel()
            }
        }

        // What every model actually received — same recording object for all.
        Rectangle {
            visible: Object.keys(benchCtl.meta).length > 0
            Layout.fillWidth: true
            radius: 8
            color: theme.surface_alt
            border.color: theme.border
            implicitHeight: metaCol.implicitHeight + 16
            ColumnLayout {
                id: metaCol
                anchors.fill: parent
                anchors.margins: 10
                spacing: 3
                Text {
                    text: "Run " + (benchCtl.meta.status || "")
                    color: theme.text
                    font.pixelSize: 12
                    font.weight: Font.Bold
                }
                Text {
                    visible: benchCtl.meta.n_recordings > 1
                    text: benchCtl.meta.n_recordings + " recordings: "
                          + (benchCtl.meta.recording_names || []).join(", ")
                    color: theme.text_secondary
                    font.pixelSize: 10
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }
                GridLayout {
                    visible: benchCtl.meta.recording !== undefined
                    columns: 2
                    columnSpacing: 10
                    rowSpacing: 2
                    Repeater {
                        model: card.briefRows()
                        delegate: RowLayout {
                            required property var modelData
                            Text { text: modelData.k; color: theme.text_muted; font.pixelSize: 10; Layout.preferredWidth: 70 }
                            Text { text: modelData.v; color: theme.text; font.pixelSize: 10 }
                        }
                    }
                }
                Text {
                    visible: benchCtl.meta.fingerprint !== undefined && benchCtl.meta.fingerprint !== ""
                    text: "fingerprint " + String(benchCtl.meta.fingerprint || "")
                    color: theme.text_muted
                    font.pixelSize: 10
                }
                Text {
                    visible: (benchCtl.meta.warnings || []).length > 0
                    text: (benchCtl.meta.warnings || []).length + " warning(s)"
                    color: theme.warning
                    font.pixelSize: 10
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }
                Text {
                    visible: benchCtl.meta.error !== undefined && benchCtl.meta.error !== null
                    text: String(benchCtl.meta.error || "")
                    color: theme.error
                    font.pixelSize: 10
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }
            }
        }
    }

    function briefRows() {
        var r = benchCtl.meta.recording || {};
        var rows = [];
        if (r.modality) rows.push({k: "modality", v: r.modality});
        if (r.sampling_rate) rows.push({k: "sfreq", v: r.sampling_rate + " Hz"});
        if (r.n_channels !== undefined) rows.push({k: "channels", v: r.n_channels});
        if (r.n_samples !== undefined) rows.push({k: "samples", v: r.n_samples});
        if (r.duration_s !== undefined && r.duration_s !== null)
            rows.push({k: "duration", v: r.duration_s + " s"});
        if (r.units) rows.push({k: "units", v: r.units});
        return rows;
    }
}
