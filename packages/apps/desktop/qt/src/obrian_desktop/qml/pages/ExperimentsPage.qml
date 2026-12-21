import QtQuick
import "../components"
import "../components/experiments"

Item {
    id: page

    // -- browse view ------------------------------------------------------------
    Item {
        anchors.fill: parent
        visible: !experimentsCtl.detailVisible
        ExperimentsBrowse {}
    }

    // -- detail view --------------------------------------------------------------
    Item {
        anchors.fill: parent
        visible: experimentsCtl.detailVisible
        ResultDetail {}
    }

    // -- new experiment wizard -----------------------------------------------------
    WizardDialog {}
}
