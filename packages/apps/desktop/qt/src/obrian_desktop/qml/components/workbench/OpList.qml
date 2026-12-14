import QtQuick
import QtQuick.Layouts
import "../../components"

// Scrollable pipeline editor — saved configs, compatibility issues,
// ordered op cards + preview summary.
Flickable {
    id: flick
    clip: true
    contentHeight: col.implicitHeight + 16

    // Saved pipeline id currently shown in the picker (parallel to pipeModel).
    property string currentPipeId: ""
    readonly property var pipeModel: workbenchCtl.pipelines.map(function(p) {
        return p.name + "  ·  " + p.ops.length + " step" + (p.ops.length === 1 ? "" : "s");
    })

    function pipeIdAt(index) {
        var pipes = workbenchCtl.pipelines;
        return index >= 0 && index < pipes.length ? pipes[index].id : "";
    }

    ColumnLayout {
        id: col
        width: flick.width
        spacing: 10

        // Saved pipeline configs — load / save / delete.
        Rectangle {
            Layout.fillWidth: true
            implicitHeight: pipeRow.implicitHeight + 16
            radius: 9
            color: theme.surface
            border.color: theme.border
            RowLayout {
                id: pipeRow
                anchors.fill: parent
                anchors.margins: 8
                spacing: 8
                Text {
                    text: "Pipelines"
                    color: theme.text_secondary
                    font.pixelSize: 11
                    font.weight: Font.Bold
                }
                OptionCombo {
                    id: pipePicker
                    Layout.fillWidth: true
                    model: flick.pipeModel
                    enabled: flick.pipeModel.length > 0
                    onActivated: function(index) {
                        flick.currentPipeId = flick.pipeIdAt(index);
                        if (flick.currentPipeId !== "")
                            workbenchCtl.loadPipeline(flick.currentPipeId);
                    }
                }
                Input {
                    id: pipeName
                    Layout.preferredWidth: 130
                    placeholderText: "name…"
                }
                AppButton {
                    text: "Save"
                    kind: "ghost"
                    enabled: workbenchCtl.ops.length > 0
                    onClicked: {
                        var n = pipeName.text.trim();
                        if (n === "") return;
                        workbenchCtl.savePipeline(n);
                        pipeName.text = "";
                    }
                }
                AppButton {
                    text: "Delete"
                    kind: "ghost"
                    enabled: flick.currentPipeId !== ""
                    onClicked: {
                        if (flick.currentPipeId !== "")
                            workbenchCtl.deletePipeline(flick.currentPipeId);
                        flick.currentPipeId = "";
                        pipePicker.currentIndex = 0;
                    }
                }
            }
        }
        OpPalette {
            id: palette
            Layout.fillWidth: true
            Layout.preferredHeight: palette.implicitHeight
        }

        // Compatibility issues for the current source + pipeline.
        Repeater {
            model: workbenchCtl.issues
            delegate: Rectangle {
                required property var modelData
                Layout.fillWidth: true
                implicitHeight: issText.implicitHeight + 12
                radius: 7
                color: modelData.level === "error"
                       ? Qt.rgba(theme.error.r, theme.error.g, theme.error.b, 0.10)
                       : Qt.rgba(theme.warning.r, theme.warning.g, theme.warning.b, 0.10)
                border.color: modelData.level === "error" ? theme.error : theme.warning
                Text {
                    id: issText
                    anchors.fill: parent
                    anchors.margins: 6
                    text: (modelData.level === "error" ? "✕ " : "⚠ ")
                          + "step " + (modelData.index + 1) + ": " + modelData.message
                    color: modelData.level === "error" ? theme.error : theme.warning
                    font.pixelSize: 11
                    wrapMode: Text.Wrap
                }
            }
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
                        var mem = (p.est_text || "") + (p.memory_level === "warn" ? " — may be heavy" : "");
                        return p.n_channels + " ch × " + p.n_times + " samples"
                               + (p.sampling_rate ? " @ " + Math.round(p.sampling_rate) + " Hz" : "")
                               + (p.duration_s !== null && p.duration_s !== undefined
                                  ? " ≈ " + p.duration_s + " s" : "")
                               + (mem ? "\n" + mem : "");
                    }
                    color: workbenchCtl.previewInfo.memory_level === "warn" ? theme.warning : theme.text
                    font.pixelSize: 12
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }
            }
        }
    }
}
