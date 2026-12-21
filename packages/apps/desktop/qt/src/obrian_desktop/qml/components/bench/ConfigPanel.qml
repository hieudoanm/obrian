import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../../components"

// Left rail — recording picker, run config, run/cancel, run metadata.
Card {
    id: card
    Layout.preferredWidth: 300
    Layout.fillHeight: true
    Layout.minimumHeight: 200

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10

        Text {
            text: "Benchmark Lab"
            color: theme.text
            font.pixelSize: 15
            font.weight: Font.Bold
        }
        Text {
            text: "Recording"
            color: theme.text_muted
            font.pixelSize: 10
            font.weight: Font.Bold
        }

        ListView {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 70
            Layout.maximumHeight: 200
            clip: true
            spacing: 2
            model: benchCtl.recordings

            delegate: Rectangle {
                width: ListView.view.width
                height: 32
                radius: 7
                color: benchCtl.selectedId === modelData.id ? theme.hover : "transparent"
                Text {
                    anchors.fill: parent
                    anchors.leftMargin: 10
                    verticalAlignment: Text.AlignVCenter
                    text: modelData.name
                    color: theme.text
                    font.pixelSize: 12
                    elide: Text.ElideRight
                }
                MouseArea {
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: benchCtl.selectRecording(modelData.id)
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 2
                Text { text: "Warmup runs"; color: theme.text_secondary; font.pixelSize: 11 }
                SpinBox {
                    from: 0; to: 10
                    value: benchCtl.warmupRuns
                    onValueModified: benchCtl.setWarmupRuns(value)
                }
            }
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 2
                Text { text: "Measured runs"; color: theme.text_secondary; font.pixelSize: 11 }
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
                enabled: benchCtl.selectedId !== "" && !benchCtl.busy
                onClicked: benchCtl.run()
            }
            AppButton {
                text: "Cancel"
                kind: "ghost"
                visible: benchCtl.busy
                onClicked: benchCtl.cancel()
            }
        }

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
                    visible: benchCtl.meta.fingerprint !== undefined && benchCtl.meta.fingerprint !== ""
                    text: "recording " + String(benchCtl.meta.fingerprint || "")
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
                    visible: benchCtl.meta.error !== undefined
                    text: String(benchCtl.meta.error || "")
                    color: theme.error
                    font.pixelSize: 10
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }
            }
        }
    }
}
