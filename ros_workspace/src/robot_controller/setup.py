from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'robot_controller'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='kovan',
    maintainer_email='yusufhanali22@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'head_detector = robot_controller.head_detector.head_detector:main',
            'controller = robot_controller.robot_control.new_controller:main',
            'watchdog = robot_controller.robot_control.watchdog:main',
            'breathe_and_gazing = robot_controller.breathing_gazing.breathe_and_gazing:main',
            'transform_controller = robot_controller.head_detector.transform_controller:main',
            'head_mimic = robot_controller.experiment.head_mimic:main',
            'neo_mimic = robot_controller.experiment.neo_mimic:main',
            'experiment_graspnet = robot_controller.experiment.exp_src_graspnet:main',
            'grasp_manager = robot_controller.contact_graspnet.grasp:main',
            'object_locator = robot_controller.experiment.object_locator:main',
            'experiment_optitrack = robot_controller.experiment.exp_src_optitrack:main',
            'video_recorder = robot_controller.data_collection.video_recorder:main',
            'optitrack_calibrator = robot_controller.calibration.optitrack_calibrator:main',
        ],
    },
)
