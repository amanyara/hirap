#!/bin/bash

function modify_afs_client_port(){
    SYS_AFS_MOUNT_PORT=${SYS_AFS_MOUNT_PORT:-0}
    if [[ -n ${SYS_AFS_MOUNT_PORT} ]]; then
        pushd /opt/afs_mount/conf
        echo "will update afs_client port: 24789 to ${SYS_AFS_MOUNT_PORT}"
        sed -i 's/24789/'"${SYS_AFS_MOUNT_PORT}"'/g' afs_mount.conf
        if [[ $? -ne 0 ]];then
            echo "update afs_client port failed"
        fi
        popd
    fi
}

ENV_RUN_WORKSPACE=`pwd`
echo "[INFO]: k8s job workspace ${ENV_RUN_WORKSPACE}"

if [ `echo $3 | grep ${ENV_RUN_WORKSPACE} | wc -l` = '1' ]; then
    mkdir -p $3
    mkdir -p log
    modify_afs_client_port
    cd /opt/afs_mount
    nohup ./bin/afs_mount -n --username=$1 --password=$2 $3 $4 &> ${ENV_RUN_WORKSPACE}/log/afs_mount.log &
    echo "[INFO]: afs mounted."
    if [ $? -ne 0 ]; then
        echo "[ERROR]: mpirun hang failed!"
        exit 1
    fi
    sleep 3
    cd - &> /dev/null
    exit 0
else
    echo "[ERROR]: mount point must under work_dir!"
    exit 1
fi
