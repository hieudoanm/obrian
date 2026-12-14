import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../../components"

// Right-hand viewer — NIfTI slice preview or file-kind summary.
Card {
    id: card
    Layout.fillWidth: true
    Layout.fillHeight: true
    Layout.minimumHeight: 220

    property var info: datasetsCtl.fileInfo
    property var vol: datasetsCtl.volumeInfo
    property var sl: datasetsCtl.sliceInfo

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 8

        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            Text {
                text: card.info.name || "Viewer"
                color: theme.text
                font.pixelSize: 13
                font.weight: Font.Bold
                elide: Text.ElideMiddle
                Layout.fillWidth: true
            }
            Text {
                visible: card.vol.ok === true
                text: "shape " + (card.vol.shape || []).join(" × ")
                color: theme.text_muted
                font.pixelSize: 10
            }
        }

        // NIfTI volume: slice image + axis/index controls
        ColumnLayout {
            visible: card.info.kind === "volume" && card.vol.ok === true
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 6

            Rectangle {
                Layout.fillWidth: true
                Layout.fillHeight: true
                radius: 8
                color: "#000000"
                clip: true

                Image {
                    anchors.fill: parent
                    anchors.margins: 4
                    fillMode: Image.PreserveAspectFit
                    source: card.sl.ok === true && card.sl.png_b64
                            ? "data:image/png;base64," + card.sl.png_b64 : ""
                }
                Text {
                    anchors.centerIn: parent
                    visible: !card.sl.ok
                    text: card.sl.error ? String(card.sl.error) : "Loading slice…"
                    color: theme.text_secondary
                    font.pixelSize: 11
                }
            }

            RowLayout {
                Layout.fillWidth: true
                spacing: 6
                Repeater {
                    model: ["axial", "coronal", "sagittal"]
                    delegate: AppButton {
                        text: modelData
                        kind: card.sl.axis === modelData ? "primary" : "ghost"
                        onClicked: datasetsCtl.setSliceAxis(modelData)
                    }
                }
                Item { Layout.fillWidth: true }
                Text {
                    text: "slice " + (card.sl.index ?? 0) + " / " + (card.sl.max_index ?? 0)
                    color: theme.text_muted
                    font.pixelSize: 10
                }
            }
            Slider {
                Layout.fillWidth: true
                from: 0
                to: Math.max(0, (card.sl.max_index ?? 0))
                value: card.sl.index ?? 0
                onMoved: datasetsCtl.setSliceIndex(Math.round(value))
            }

            // 4-D timepoint navigation (fMRI etc.)
            RowLayout {
                visible: (card.sl.time_max ?? 0) > 0
                Layout.fillWidth: true
                spacing: 6
                Text { text: "t"; color: theme.text_muted; font.pixelSize: 10 }
                Slider {
                    Layout.fillWidth: true
                    from: 0
                    to: Math.max(0, (card.sl.time_max ?? 0))
                    value: card.sl.time ?? 0
                    onMoved: datasetsCtl.setSliceTime(Math.round(value))
                }
                Text {
                    text: (card.sl.time ?? 0) + " / " + (card.sl.time_max ?? 0)
                    color: theme.text_muted
                    font.pixelSize: 10
                }
            }

            Text {
                Layout.fillWidth: true
                text: "min " + (card.sl.min ?? 0).toFixed(3)
                      + "  max " + (card.sl.max ?? 0).toFixed(3)
                      + "  mean " + (card.sl.mean ?? 0).toFixed(3)
                color: theme.text_muted
                font.pixelSize: 10
            }

            // orientation + coordinates
            Text {
                Layout.fillWidth: true
                text: "orientation " + (card.sl.orientation || card.vol.orientation || "unknown")
                      + "   voxel " + JSON.stringify(card.sl.voxel || [])
                      + "   world " + JSON.stringify(card.sl.world_mm || [])
                color: theme.text_muted
                font.pixelSize: 10
                elide: Text.ElideMiddle
            }

            // intensity window (display only)
            RowLayout {
                Layout.fillWidth: true
                spacing: 6
                Text { text: "window"; color: theme.text_muted; font.pixelSize: 10 }
                TextField {
                    id: vminField
                    Layout.preferredWidth: 70
                    placeholderText: "min"
                    font.pixelSize: 10
                }
                TextField {
                    id: vmaxField
                    Layout.preferredWidth: 70
                    placeholderText: "max"
                    font.pixelSize: 10
                }
                AppButton {
                    text: "Apply"
                    kind: "ghost"
                    enabled: vminField.text !== "" && vmaxField.text !== ""
                    onClicked: datasetsCtl.setSliceWindow(parseFloat(vminField.text), parseFloat(vmaxField.text))
                }
                AppButton {
                    text: "Auto"
                    kind: "ghost"
                    onClicked: { vminField.text = ""; vmaxField.text = ""; datasetsCtl.resetSliceWindow() }
                }
            }
        }

        // Placeholder states
        EmptyState {
            visible: card.info.kind === undefined || card.info.kind === ""
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.alignment: Qt.AlignHCenter
            iconName: "datasets"
            titleText: "Select a file"
            messageText: "Pick a file from the inventory to inspect it. NIfTI volumes get an axial/coronal/sagittal slice viewer."
        }
        EmptyState {
            visible: card.info.kind === "signal"
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.alignment: Qt.AlignHCenter
            iconName: "recordings"
            titleText: card.info.name || "Signal file"
            messageText: "Signal recordings can be imported into the Recordings library for full inspection."
            actionText: "Open Recordings"
            onActionClicked: app.navigate("recordings")
        }
        ErrorState {
            visible: card.info.kind === "volume" && card.vol.ok === false
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.alignment: Qt.AlignHCenter
            titleText: "Cannot read volume"
            messageText: card.vol.error ? String(card.vol.error) : "Unknown error"
        }
    }
}
