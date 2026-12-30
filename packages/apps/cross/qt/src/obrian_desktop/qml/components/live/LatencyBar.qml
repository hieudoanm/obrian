import QtQuick
import QtQuick.Layouts

// Encode-latency honesty bar — mean/max vs stride budget, visible at a glance.
Rectangle {
    id: bar
    Layout.fillWidth: true
    implicitHeight: 52
    radius: 8
    color: theme.surface_alt
    border.color: theme.line

    property var lat: liveCtl.latency
    property real ratio: lat.ratio || 0

    RowLayout {
        anchors.fill: parent
        anchors.margins: 12
        spacing: 14

        ColumnLayout {
            spacing: 2
            Text {
                text: "Encode latency"
                color: theme.text_secondary
                font.pixelSize: 10
            }
            Text {
                text: liveCtl.windowIndex > 0
                      ? "mean " + (lat.mean_s || 0) + "s · max " + (lat.max_s || 0) + "s"
                      : "—"
                color: theme.text
                font.pixelSize: 12
                font.weight: Font.Medium
            }
        }

        ColumnLayout {
            Layout.fillWidth: true
            spacing: 4
            Rectangle {
                Layout.fillWidth: true
                height: 8
                radius: 4
                color: theme.bg
                // fill = encode/stride ratio; full bar means consuming the whole budget
                Rectangle {
                    width: parent.width * Math.min(1.0, bar.ratio)
                    height: parent.height
                    radius: 4
                    color: bar.ratio < 0.6 ? theme.success
                           : bar.ratio < 1.0 ? theme.warning : theme.error
                }
            }
            Text {
                text: liveCtl.windowIndex > 0
                      ? (lat.keeping_up
                         ? "keeping up — " + Math.round((lat.ratio || 0) * 100) + "% of the " + (lat.step_s || 0) + "s stride budget"
                         : "BEHIND real time — encode takes longer than the stride")
                      : "start streaming to measure"
                color: liveCtl.windowIndex > 0 && !lat.keeping_up ? theme.error : theme.text_muted
                font.pixelSize: 10
            }
        }

        ColumnLayout {
            spacing: 2
            Text {
                text: "Windows"
                color: theme.text_secondary
                font.pixelSize: 10
            }
            Text {
                text: liveCtl.windowIndex
                color: theme.text
                font.pixelSize: 12
                font.weight: Font.Medium
            }
        }
        ColumnLayout {
            spacing: 2
            visible: liveCtl.droppedSamples > 0
            Text {
                text: "Dropped"
                color: theme.text_secondary
                font.pixelSize: 10
            }
            Text {
                text: liveCtl.droppedSamples
                color: theme.error
                font.pixelSize: 12
                font.weight: Font.Medium
            }
        }
    }
}
