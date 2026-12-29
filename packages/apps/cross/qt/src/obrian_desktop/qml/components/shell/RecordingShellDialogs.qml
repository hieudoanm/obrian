import QtQuick
import QtQuick.Controls
import Qt.labs.platform as Labs
import ".."

// Recordings dialogs — import probe, relink, export, derive, remove confirm.
Item {
    id: root

    Connections {
        target: recordingsCtl
        function onImportRequested() { importDialog.open() }
        function onErrorOccurred(msg) { app.notify("Recordings", msg) }
        function onRemoveRequested(id) {
            recRemoveDialog.itemName = "this recording"
            recRemoveDialog.open()
        }
        function onExportRequested(kind, json, suggestedName) {
            recordingExportDialog.title = "Export " + kind
            recordingExportDialog.open()
        }
        function onBidsExportRequested() { bidsFolderDialog.open() }
        function onRelinkRequested(id) { relinkDialog.open() }
        function onDeriveDialogRequested() { deriveDialog.open() }
    }

    ConfirmDialog {
        id: recRemoveDialog
        dialogTitle: "Remove recording"
        message: "Remove " + itemName + " from the library? The file on disk is not deleted."
        dangerText: "Remove"
        onConfirmed: recordingsCtl.confirmRemove()
    }

    // Import recording — pick a file, then probe metadata
    Labs.FileDialog {
        id: importDialog
        title: "Import recording"
        fileMode: Labs.FileDialog.OpenFile
        nameFilters: ["Neuro data (*.npy *.npz *.fif *.edf *.bdf *.vhdr *.snirf *.nir *.hdr)", "All files (*)"]
        onAccepted: recordingsCtl.probeImport(selectedFile)
    }

    // Import probe confirmation — shows probed metadata before registering
    Dialog {
        id: probeDialog
        anchors.centerIn: parent
        modal: true
        standardButtons: Dialog.NoButton
        property string pName: ""
        property string pModality: ""
        property string pSfreq: ""
        property string pCh: ""
        property string pDur: ""
        property string pFmt: ""
        background: Rectangle { radius: 10; color: theme.surface; border.color: theme.border }
        header: Text {
            text: "Import recording"
            color: theme.text; font.pixelSize: 15; font.weight: Font.DemiBold; padding: 16
        }
        contentItem: Column {
            spacing: 14
            Grid {
                columns: 2
                columnSpacing: 24
                rowSpacing: 8
                Repeater {
                    model: [
                        { k: "Name", v: probeDialog.pName },
                        { k: "Modality", v: probeDialog.pModality },
                        { k: "Sampling rate", v: probeDialog.pSfreq },
                        { k: "Channels", v: probeDialog.pCh },
                        { k: "Duration", v: probeDialog.pDur },
                        { k: "Format", v: probeDialog.pFmt }
                    ]
                    delegate: Row {
                        spacing: 8
                        Text { text: modelData.k; color: theme.text_muted; font.pixelSize: 12; width: 90 }
                        Text { text: modelData.v; color: theme.text; font.pixelSize: 13 }
                    }
                }
            }
            Row {
                anchors.right: parent.right
                spacing: 8
                AppButton { text: "Cancel"; kind: "ghost"; onClicked: probeDialog.close() }
                AppButton {
                    text: "Import"
                    onClicked: { probeDialog.close(); recordingsCtl.confirmImport() }
                }
            }
        }
    }
    Connections {
        target: recordingsCtl
        function onImportProbeReady(name, modality, sfreq, ch, dur, fmt) {
            if (name === "") { probeDialog.close(); return }
            probeDialog.pName = name
            probeDialog.pModality = modality
            probeDialog.pSfreq = sfreq
            probeDialog.pCh = ch
            probeDialog.pDur = dur
            probeDialog.pFmt = fmt
            probeDialog.open()
        }
    }

    // Relink a library entry whose file moved
    Labs.FileDialog {
        id: relinkDialog
        title: "Relink recording — choose the moved file"
        fileMode: Labs.FileDialog.OpenFile
        nameFilters: ["Neuro data (*.npy *.npz *.fif *.edf *.bdf *.vhdr *.snirf *.nir *.hdr)", "All files (*)"]
        onAccepted: recordingsCtl.confirmRelink(selectedFile)
    }

    // Export metadata / annotations JSON produced by the recordings controller
    Labs.FileDialog {
        id: recordingExportDialog
        title: "Export JSON"
        fileMode: Labs.FileDialog.SaveFile
        nameFilters: ["JSON (*.json)"]
        onAccepted: recordingsCtl.confirmExport(selectedFile)
    }

    // BIDS derivative export — pick the dataset root folder
    Labs.FolderDialog {
        id: bidsFolderDialog
        title: "Export BIDS derivative — choose dataset folder"
        onAccepted: recordingsTransfer.exportBidsDerivative(selectedFolder)
    }

    // Save the current signal-viewer window as a derived .npy recording
    Labs.FileDialog {
        id: deriveDialog
        title: "Save window as derived recording"
        fileMode: Labs.FileDialog.SaveFile
        nameFilters: ["NumPy array (*.npy)"]
        onAccepted: recordingsCtl.confirmDerive(selectedFile)
    }
}
