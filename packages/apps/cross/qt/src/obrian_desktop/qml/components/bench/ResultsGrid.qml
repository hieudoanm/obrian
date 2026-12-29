import QtQuick
import QtQuick.Layouts
import "../../components"

// Results grid — one card per model with status, latency, memory, compat.
Flickable {
    id: flick
    clip: true
    contentHeight: grid.implicitHeight + 16

    GridLayout {
        id: grid
        width: flick.width
        columns: Math.max(1, Math.floor(flick.width / 340))
        columnSpacing: 12
        rowSpacing: 12

        Repeater {
            model: benchCtl.summary
            delegate: Card {
                required property var modelData
                Layout.fillWidth: true
                implicitHeight: resCol.implicitHeight + 24

                ColumnLayout {
                    id: resCol
                    anchors.fill: parent
                    anchors.margins: 12
                    spacing: 6

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        Rectangle {
                            width: 10; height: 10; radius: 5
                            color: modelData.status === "ok" ? theme.success
                                   : modelData.status === "error" ? theme.error
                                   : modelData.status === "cancelled" ? theme.warning
                                   : theme.text_muted
                            anchors.verticalCenter: parent.verticalCenter
                        }
                        Text {
                            text: (modelData.name || modelData.model)
                                  + (modelData.recording ? "  ·  " + modelData.recording : "")
                            color: theme.text
                            font.pixelSize: 12
                            font.weight: Font.Bold
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                        Text {
                            text: modelData.status
                            color: theme.text_muted
                            font.pixelSize: 10
                        }
                    }

                    GridLayout {
                        Layout.fillWidth: true
                        columns: 2
                        columnSpacing: 12
                        rowSpacing: 3
                        Repeater {
                            model: [
                                { k: "Compat", v: modelData.compatibility || "—" },
                                { k: "Device", v: modelData.device || "—" },
                                { k: "Load", v: modelData.load_s !== null && modelData.load_s !== undefined ? modelData.load_s.toFixed(2) + " s" : "—" },
                                { k: "Median latency", v: modelData.median_latency_s !== null && modelData.median_latency_s !== undefined ? (modelData.median_latency_s * 1000).toFixed(1) + " ms" : "—" },
                                { k: "Mean latency", v: modelData.mean_latency_s !== null && modelData.mean_latency_s !== undefined ? (modelData.mean_latency_s * 1000).toFixed(1) + " ms" : "—" },
                                { k: "Latency min–max", v: modelData.min_latency_s !== undefined && modelData.min_latency_s !== null && modelData.max_latency_s !== undefined && modelData.max_latency_s !== null ? ((modelData.min_latency_s * 1000).toFixed(1) + "–" + (modelData.max_latency_s * 1000).toFixed(1) + " ms") : "—" },
                                { k: "Memory", v: modelData.memory_bytes ? (modelData.memory_bytes / 1048576).toFixed(1) + " MB" : "—" }
                            ]
                            delegate: RowLayout {
                                required property var modelData
                                Layout.fillWidth: true
                                Text { text: modelData.k; color: theme.text_muted; font.pixelSize: 10; Layout.preferredWidth: 90 }
                                Text { text: modelData.v; color: theme.text; font.pixelSize: 10; Layout.fillWidth: true }
                            }
                        }
                    }

                    Text {
                        visible: modelData.error !== null && modelData.error !== undefined
                        text: String(modelData.error)
                        color: theme.error
                        font.pixelSize: 10
                        wrapMode: Text.Wrap
                        Layout.fillWidth: true
                    }
                    Text {
                        visible: modelData.output_shape !== null && modelData.output_shape !== undefined
                        text: "output " + JSON.stringify(modelData.output_shape)
                        color: theme.text_muted
                        font.pixelSize: 10
                    }
                    Text {
                        visible: modelData.preprocessing !== undefined && modelData.preprocessing !== ""
                        text: "input prep: " + modelData.preprocessing
                        color: theme.text_secondary
                        font.pixelSize: 10
                        wrapMode: Text.Wrap
                        Layout.fillWidth: true
                    }
                }
            }
        }

        Rectangle {
            visible: benchCtl.summary.length === 0 && !benchCtl.busy
            Layout.fillWidth: true
            Layout.preferredHeight: 80
            radius: 9
            color: theme.surface
            border.color: theme.border
            Text {
                anchors.centerIn: parent
                text: "No results yet — pick a recording and models, then Run."
                color: theme.text_muted
                font.pixelSize: 11
            }
        }
    }
}
