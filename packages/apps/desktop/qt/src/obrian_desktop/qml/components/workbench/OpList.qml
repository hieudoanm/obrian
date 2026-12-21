import QtQuick
import QtQuick.Layouts
import "../../components"

// Scrollable pipeline editor — ordered op cards + preview summary.
Flickable {
    id: flick
    clip: true
    contentHeight: col.implicitHeight + 16

    ColumnLayout {
        id: col
        width: flick.width
        spacing: 10

        OpPalette {
            id: palette
            Layout.fillWidth: true
            Layout.preferredHeight: palette.implicitHeight
        }

        Repeater {
            model: workbenchCtl.ops
            delegate: OpCard {
                required property var modelData
                op: modelData
                Layout.alignment: Qt.AlignLeft
            }
        }

        Rectangle {
            visible: workbenchCtl.ops.length === 0
            Layout.fillWidth: true
            implicitHeight: 60
            radius: 9
            color: theme.surface
            border.color: theme.border
            Text {
                anchors.centerIn: parent
                text: "Pipeline is empty — pick a source recording and add ops."
                color: theme.text_muted
                font.pixelSize: 11
            }
        }

        // Output preview
        Rectangle {
            visible: Object.keys(workbenchCtl.previewInfo).length > 0
            Layout.fillWidth: true
            implicitHeight: prevCol.implicitHeight + 18
            radius: 9
            color: theme.surface_alt
            border.color: theme.border
            ColumnLayout {
                id: prevCol
                anchors.fill: parent
                anchors.margins: 10
                spacing: 3
                Text {
                    text: "Estimated output"
                    color: theme.text_muted
                    font.pixelSize: 10
                    font.weight: Font.Bold
                }
                Text {
                    text: {
                        var p = workbenchCtl.previewInfo;
                        return p.n_channels + " ch × " + p.n_times + " samples"
                               + (p.sampling_rate ? " @ " + Math.round(p.sampling_rate) + " Hz" : "")
                               + (p.duration_s !== null && p.duration_s !== undefined
                                  ? " ≈ " + p.duration_s + " s" : "");
                    }
                    color: theme.text
                    font.pixelSize: 12
                }
            }
        }
    }
}
