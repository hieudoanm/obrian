import QtQuick
import QtQuick.Layouts
import "../../components"

// Side-by-side comparison of selected saved runs — factual metrics only.
Flickable {
    id: flick
    visible: benchCtl.compareRows.length > 0
    Layout.fillWidth: true
    Layout.preferredHeight: Math.min(230, col.implicitHeight + 12)
    clip: true
    contentHeight: col.implicitHeight + 8

    ColumnLayout {
        id: col
        width: flick.width
        spacing: 3

        // header
        RowLayout {
            Layout.fillWidth: true
            spacing: 10
            Repeater {
                model: [
                    {t: "Run", w: 110}, {t: "Recording", w: 110}, {t: "Model", w: 120},
                    {t: "Status", w: 55}, {t: "Median", w: 60}, {t: "Mean", w: 60},
                    {t: "Mem", w: 65}, {t: "Load", w: 55}
                ]
                delegate: Text {
                    required property var modelData
                    text: modelData.t
                    color: theme.text_muted
                    font.pixelSize: 10
                    font.weight: Font.Bold
                    Layout.preferredWidth: modelData.w
                }
            }
            Text { text: "Device"; color: theme.text_muted; font.pixelSize: 10; font.weight: Font.Bold; Layout.fillWidth: true }
        }

        Repeater {
            model: benchCtl.compareRows
            delegate: RowLayout {
                required property var modelData
                Layout.fillWidth: true
                spacing: 10

                Text { text: modelData.run_label; color: theme.text_secondary; font.pixelSize: 10; elide: Text.ElideRight; Layout.preferredWidth: 110 }
                Text { text: modelData.recording; color: theme.text_secondary; font.pixelSize: 10; elide: Text.ElideRight; Layout.preferredWidth: 110 }
                Text { text: modelData.name || modelData.model; color: theme.text; font.pixelSize: 10; elide: Text.ElideRight; Layout.preferredWidth: 120 }
                Text {
                    text: modelData.status
                    color: modelData.status === "ok" ? theme.success
                           : modelData.status === "error" ? theme.error : theme.warning
                    font.pixelSize: 10
                    Layout.preferredWidth: 55
                }
                Text { text: modelData.median_ms !== null && modelData.median_ms !== undefined ? modelData.median_ms.toFixed(1) + " ms" : "—"; color: theme.text; font.pixelSize: 10; Layout.preferredWidth: 60 }
                Text { text: modelData.mean_ms !== null && modelData.mean_ms !== undefined ? modelData.mean_ms.toFixed(1) + " ms" : "—"; color: theme.text; font.pixelSize: 10; Layout.preferredWidth: 60 }
                Text { text: modelData.memory_mb !== null && modelData.memory_mb !== undefined ? modelData.memory_mb.toFixed(1) + " MB" : "—"; color: theme.text; font.pixelSize: 10; Layout.preferredWidth: 65 }
                Text { text: modelData.load_s !== null && modelData.load_s !== undefined ? modelData.load_s.toFixed(2) + " s" : "—"; color: theme.text; font.pixelSize: 10; Layout.preferredWidth: 55 }
                Text { text: modelData.device || "—"; color: theme.text_muted; font.pixelSize: 10; elide: Text.ElideRight; Layout.fillWidth: true }
            }
        }
    }
}
