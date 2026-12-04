Y-90 CT conversion
==================

Recipe for resampling a DICOM CT series onto the ``128 × 128 × 128``
(4.2578 mm isotropic) SPECT grid and converting it to density and 150 keV
attenuation maps for the restricted Y-90 study (see :doc:`/datasets` for data
access and scanner metadata).

Core CT loading and conversion require NumPy and ``pydicom``. Backend-specific
resampling additionally requires:

- **STIR**: ``stir`` and ``stir.extra``;
- **SIRF**: ``sirf.Reg``, ``sirf.STIR`` and ``nibabel``;
- **PyTomography**: ``pytomography`` and ``scipy`` (``scipy.ndimage`` is only
  needed for PyTomography resampling and the optional registration-gate check,
  not for CT loading or STIR/SIRF conversion).

1. Patient-to-SPECT affine
--------------------------

Sort CT slices along the slice normal from ``ImagePositionPatient``, check
matching series/frame UIDs and uniform axial spacing, and apply
``RescaleSlope`` / ``RescaleIntercept`` to get HU. Because the Mediso NM DICOM
header gives the detector centre in x and z but omits patient y, take y from
the CT ``TableHeight`` tag:

.. code-block:: python

   import numpy as np
   import pydicom

   VOXEL_SIZE_MM = 4.2578
   GRID_CENTRE = (128 - 1) / 2.0  # 63.5

   def patient_to_spect_affine(nm_file, table_height, ct_frame_uid):
       nm = pydicom.dcmread(nm_file, stop_before_pixels=True)
       if str(nm.FrameOfReferenceUID) != ct_frame_uid:
           raise ValueError("NM and CT frames of reference differ")
       det = nm.DetectorInformationSequence[0]
       pos = np.array(det.ImagePositionPatient, float)
       ori = np.array(det.ImageOrientationPatient, float)
       centre = pos + (ori[:3] + ori[3:]) * GRID_CENTRE * VOXEL_SIZE_MM

       affine = np.diag([VOXEL_SIZE_MM, VOXEL_SIZE_MM, -VOXEL_SIZE_MM, 1.0])
       affine[:3, 3] = [
           centre[0] - GRID_CENTRE * VOXEL_SIZE_MM,
           table_height - GRID_CENTRE * VOXEL_SIZE_MM,
           centre[2] + GRID_CENTRE * VOXEL_SIZE_MM,
       ]
       return affine

2. Resample onto the SPECT grid
-------------------------------

Choose one backend route, padding voxels outside CT coverage to ``-1000`` HU:

- **SIRF**: convert LPS affines to RAS NIfTI and store ``HU + 1000`` before
  calling ``NiftyResample`` with zero padding, then subtract ``1000.0`` so
  out-of-FOV padding lands at ``-1000`` HU:

  .. code-block:: python

     import nibabel as nib
     import sirf.Reg as Reg

     LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])
     ct_pos = np.clip(ct_hu.transpose(2, 1, 0), -1000.0, 3000.0) + 1000.0
     nib.save(nib.Nifti1Image(ct_pos.astype(np.float32), LPS_TO_RAS @ ct_affine), "ct_hu.nii")
     nib.save(nib.Nifti1Image(np.zeros((128, 128, 128), np.float32), LPS_TO_RAS @ target_affine), "ref.nii")

     ct_img = Reg.NiftiImageData3D("ct_hu.nii")
     resampler = Reg.NiftyResample()
     resampler.set_reference_image(Reg.NiftiImageData3D("ref.nii"))
     resampler.set_floating_image(ct_img)
     resampler.set_interpolation_type_to_linear()
     resampler.set_padding_value(0)
     resampler.add_transformation(Reg.AffineTransformation(np.eye(4)))
     hu_grid = np.asarray(resampler.forward(ct_img).as_array(), np.float32).transpose(2, 1, 0) - 1000.0

- **STIR**: write the z-reversed CT with ``STIRSPECTImageDataBuilder``, set its
  origin in the SPECT physical frame with ``image.set_origin(...)``, call
  ``stir.zoom_image(output, ct_image, stir.ZoomOptions(stir.ZoomOptions.preserve_values))``,
  and set voxels outside CT coverage to ``-1000.0`` HU.
- **PyTomography**: ``pytomography.io.SPECT.dicom.open_multifile`` shifts the
  CT y origin by ``-TableHeight`` for Mediso data, so shift both ``ct_affine``
  and ``target_affine`` y origins by ``-table_height`` and resample with
  ``scipy.ndimage.affine_transform(..., cval=-1000.0, order=1)``. (Native
  ``get_attenuation_map_from_CT_slices`` returns zeros on this header because
  its Mediso projection affine ignores row direction and ``TableHeight``.)

3. Convert HU to density and attenuation
----------------------------------------

.. code-block:: python

   from simind_python_connector.converters.attenuation import (
       hu_to_attenuation,
       hu_to_density_schneider,
   )

   density = hu_to_density_schneider(hu_grid)   # g/cm^3 for SIMIND
   mu_150 = hu_to_attenuation(hu_grid, 150.0)   # cm^-1 at 150 keV

Registration check
------------------

Verify alignment against the vendor ``umap_zoomed`` map before converting
(never convert ``umap_zoomed`` to density, as its photon energy is unknown).
Figure 1 shows the STIR-route overlay: the Euclidean subvoxel offset—measured
by normalised cross-correlation with quadratic peak refinement inside a
1-voxel-eroded body mask (``CT coverage & HU > -400 & umap > 0``)—is
0.409 voxels (1.74 mm), passing the 1.0-voxel gate (SIRF gives 0.296 voxels /
1.26 mm; PyTomography gives 0.254 voxels / 1.08 mm).

.. figure:: /_static/examples/y90_ct_conversion/registration.png
   :alt: CT and vendor attenuation-map overlay after registration
   :width: 100%

   Figure 1. STIR-route 150 keV CT attenuation map (red) overlaid on
   ``umap_zoomed`` (green).

.. figure:: /_static/examples/y90_ct_conversion/maps.png
   :alt: Resampled CT HU, Schneider density and 150 keV attenuation maps
   :width: 100%

   Figure 2. Axial slice (k=64) of the resampled CT HU, Schneider density and
   150 keV attenuation maps.
