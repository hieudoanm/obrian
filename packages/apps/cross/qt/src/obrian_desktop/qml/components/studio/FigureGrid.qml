import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../../components"

// Figure canvas — scrollable grid of rendered PNGs + run metadata.
Flickable {
    id: flick
    clip: true
    contentHeight: col.implicitHeight + 16

    ColumnLayout {
        id: col
        width: flick.width
        spacing: 14

        // Info strip
        Rectangle {
            visible: Object.keys(studioCtl.info).length > 0
            Layout.fillWidth: true
            implicitHeight: infoText.implicitHeight + 18
            radius: 9
            color: studioCtl.info.error ? Qt.rgba(theme.error.r, theme.error.g, theme.error.b, 0.08)
                                        : theme.surface_alt
            border.color: studioCtl.info.error ? theme.error : theme.border
            Text {
                id: infoText
                anchors.fill: parent
                anchors.margins: 10
                text: {
                    var i = studioCtl.info;
                    if (i.error) return "Error: " + i.error;
                    var parts = [];
                    if (i.kind) parts.push(i.kind);
                    if (i.model) parts.push(i.model);
                    if (i.channels) parts.push(i.channels + " channels");
                    if (i.sfreq) parts.push(i.sfreq + " Hz");
                    if (i.status) parts.push("status " + i.status);
                    if (i.models) parts.push(i.models + " models");
                    return parts.join("  ·  ");
                }
                color: studioCtl.info.error ? theme.error : theme.text_secondary
                font.pixelSize: 11
                wrapMode: Text.Wrap
            }
        }

        BusyIndicator {
            visible: studioCtl.busy
            running: visible
            Layout.alignment: Qt.AlignHCenter
        }

        Repeater {
            model: studioCtl.figures
            delegate: Card {
                required property var modelData
                Layout.fillWidth: true
                implicitHeight: figCol.implicitHeight + 20

                ColumnLayout {
                    id: figCol
                    anchors.fill: parent
                    anchors.margins: 10
                    spacing: 6

                    Text {
                        text: modelData.title || "Figure"
                        color: theme.text
                        font.pixelSize: 12
                        font.weight: Font.Bold
                    }
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: Math.min(420, width * 0.5)
                        radius: 7
                        color: "#111111"
                        clip: true
                        Image {
                            anchors.fill: parent
                            anchors.margins: 4
                            fillMode: Image.PreserveAspectFit
                            source: modelData.png_b64 ? "data:image/png;base64," + modelData.png_b64 : ""
                        }
                    }
                }
            }
        }

        EmptyState {
            visible: !studioCtl.busy && studioCtl.figures.length === 0
            Layout.fillWidth: true
            iconName: "studio"
            titleText: studioCtl.selected ? "Nothing rendered" : "Pick a file"
            messageText: studioCtl.selected
                        ? "This file produced no figures — try a .obrian result, .npz array or recording."
                        : "Choose a saved result or recording on the left, or open any supported file."
        }
    }
}
