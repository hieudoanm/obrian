import QtQuick
import QtQuick.Controls
import Qt.labs.platform as Labs
import ".."

// Recordings-page dialogs: compare picker, batch-import notice, multi-file picker.
Item {
    id: dlgs

    Dialog {
        id: compareDialog
        anchors.centerIn: parent
        modal: true
        standardButtons: Dialog.NoButton
        width: 380
        height: Math.min(420, compareList.contentHeight + 90)
        background: Rectangle { radius: 10; color: theme.surface; border.color: theme.border }
        header: Text {
            text: "Compare with…"
            color: theme.text
            font.pixelSize: 15
            font.weight: Font.DemiBold
            padding: 16
        }
        contentItem: ListView {
            id: compareList
            clip: true
            model: recordingsCompare.compareCandidates
            delegate: ItemDelegate {
                width: compareList.width
                text: modelData.name
                onClicked: {
                    recordingsCompare.pickCompare(modelData.id)
                    compareDialog.close()
                }
                contentItem: Text {
                    text: parent.text
                    color: theme.text
                    font.pixelSize: 13
                    elide: Text.ElideRight
                    leftPadding: 8
                }
                background: Rectangle {
                    radius: 6
                    color: parent.highlighted ? theme.hover : "transparent"
                }
            }
        }
    }

    // Multi-file import — probe-free batch path (same as drag & drop).
    Labs.FileDialog {
        id: multiImportDialog
        title: "Import recordings"
        fileMode: Labs.FileDialog.OpenFiles
        nameFilters: ["Neuro data (*.npy *.npz *.fif *.edf *.bdf *.vhdr *.snirf *.nir *.hdr)", "All files (*)"]
        onAccepted: recordingsTransfer.importPaths(selectedFiles)
    }

    Connections {
        target: recordingsCompare
        function onComparePickerRequested() { compareDialog.open() }
    }
    Connections {
        target: recordingsOps
        function onLocateRequested(path) {
            Qt.openUrlExternally("file://" + path)
        }
    }
    Connections {
        target: recordingsTransfer
        function onImportBatchDone(ok, fail) {
            if (ok > 0 || fail > 0) {
                app.notify("Import",
                    "Imported " + ok + " recording(s)" + (fail > 0 ? ", " + fail + " failed" : ""))
            }
        }
    }

    // exposed for the page's Import-files button
    function openMultiImport() { multiImportDialog.open() }
}
