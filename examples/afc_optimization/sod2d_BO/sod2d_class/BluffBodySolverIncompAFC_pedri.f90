! SPDX-FileCopyrightText: Barcelona Supercomputing Center (BSC)
! SPDX-License-Identifier: MIT

module BluffBodySolverIncompAFC_pedri_mod
   use mod_arrays
   use mod_nvtx
#ifndef NOACC
   use cudafor
#endif
   

   use elem_qua
   use elem_hex
   use jacobian_oper
   use quadrature_rules
   use mod_inicond_reader
   use mass_matrix
   use mod_geom
   use time_integ
   use mod_analysis
   use mod_numerical_params
   use mod_time_ops
   use mod_fluid_viscosity
   use mod_postpro
   use mod_aver
   use mod_mpi
   use mod_mpi_mesh
   use mod_hdf5
   use CFDSolverPeriodicWithBoundariesIncomp_mod
   implicit none
   private

   real(rp), allocatable, dimension(:,:)  :: rectangleControl
   integer(4),  allocatable, dimension(:) :: actionMask

   type, public, extends(CFDSolverPeriodicWithBoundariesIncomp) :: BluffBodySolverIncompAFC_pedri

      real(rp) , public  :: vo, delta, rho0, Re, aoa

      character(len=64), public :: tag, output_dir
      integer(4), public :: nRectangleControl, flag_MassConservationStrategy
      character(512), public :: fileControlName
      real(rp), public :: timeBeginActuation, timeActuation_DC, amplitudeActuation_DC, amplitudeActuation, frequencyActuation, alphaActuation

   contains
      procedure, public :: readControlRectangles => BluffBodySolverIncompAFC_pedri_readControlRectangles
      procedure, public :: getControlNodes       => BluffBodySolverIncompAFC_pedri_getControlNodes
      procedure, public :: beforeTimeIteration => BluffBodySolverIncompAFC_pedri_beforeTimeIteration
      procedure, public :: afterTimeIteration => BluffBodySolverIncompAFC_pedri_afterTimeIteration
      procedure, public :: afterDt => BluffBodySolverIncompAFC_pedri_afterDt
      procedure, public :: fillBCTypes           => BluffBodySolverIncompAFC_pedri_fill_BC_Types
      procedure, public :: initializeParameters  => BluffBodySolverIncompAFC_pedri_initializeParameters
      procedure, public :: evalInitialConditions => BluffBodySolverIncompAFC_pedri_evalInitialConditions
      procedure, public :: initialBuffer => BluffBodySolverIncompAFC_pedri_initialBuffer
   end type BluffBodySolverIncompAFC_pedri
contains

   subroutine BluffBodySolverIncompAFC_pedri_readControlRectangles(this)

      class(BluffBodySolverIncompAFC_pedri), intent(inout) :: this

      integer(rp) :: ii

      open(unit=99, file=trim(adjustl(this%fileControlName)), status='old', action='read')

      read(99,*) this%nRectangleControl

      allocate(rectangleControl(3,2*this%nRectangleControl))
      !$acc enter data create(rectangleControl(:,:))
      do ii = 1, this%nRectangleControl
         read(99, *) rectangleControl(:,2*ii-1)  ! First point [xMin, yMin, zMin]
         read(99, *) rectangleControl(:,2*ii  )  ! Second point [xMax, yMax, zMax]
         read(99, *)
      end do
      close(99)
      !$acc update device(rectangleControl(:,:))

   end subroutine BluffBodySolverIncompAFC_pedri_readControlRectangles

   subroutine BluffBodySolverIncompAFC_pedri_getControlNodes(this)

      class(BluffBodySolverIncompAFC_pedri), intent(inout) :: this

      integer(4) :: iNodeL, iRectangleControl, bcode
      real(rp)   :: xPoint, yPoint, zPoint, x1RectangleControl, x2RectangleControl, y1RectangleControl, y2RectangleControl, z1RectangleControl, z2RectangleControl

      call this%readControlRectangles()

      allocate(actionMask(numNodesRankPar))
      !$acc enter data create(actionMask(:))

      !$acc parallel loop
      do iNodeL = 1,numNodesRankPar
         actionMask(iNodeL) = 0

         if (bouCodesNodesPar(iNodeL) .lt. max_num_bou_codes) then
            bcode = bouCodesNodesPar(iNodeL)
         
            if (bcode == bc_type_unsteady_inlet) then

               do iRectangleControl = 1,this%nRectangleControl

                  ! Mesh node coordinates
                  xPoint = coordPar(iNodeL,1)
                  yPoint = coordPar(iNodeL,2)
                  zPoint = coordPar(iNodeL,3)

                  ! Control surfaces xMin, yMin, zMin, xMax, yMax, zMax coordinatess
                  x1RectangleControl = rectangleControl(1,2*iRectangleControl-1)
                  y1RectangleControl = rectangleControl(2,2*iRectangleControl-1)
                  z1RectangleControl = rectangleControl(3,2*iRectangleControl-1)

                  x2RectangleControl = rectangleControl(1,2*iRectangleControl)
                  y2RectangleControl = rectangleControl(2,2*iRectangleControl)
                  z2RectangleControl = rectangleControl(3,2*iRectangleControl)

                  ! Check if the mesh point is within the control surface limits
                  if (xPoint >= x1RectangleControl .and. xPoint <= x2RectangleControl .and. &
                     yPoint >= y1RectangleControl .and. yPoint <= y2RectangleControl .and. &
                     zPoint >= z1RectangleControl .and. zPoint <= z2RectangleControl) then

                     actionMask(iNodeL) = iRectangleControl

                     exit

                  endif
               end do
            end if
         end if
      end do
      !$acc end parallel loop

   end subroutine BluffBodySolverIncompAFC_pedri_getControlNodes

   subroutine BluffBodySolverIncompAFC_pedri_beforeTimeIteration(this)
      class(BluffBodySolverIncompAFC_pedri), intent(inout) :: this
      integer(4) :: bcode, iNodeL

      ! Open file to save the instantaneous action
      if (mpi_rank .eq. 0) open(unit=444,file=trim(adjustl(this%output_dir))//"instantaneous_action.txt",status='replace')

      ! Obtain the mask of the control nodes (>0)
      call this%getControlNodes()

      ! Initially force U=0 at the walls
      !$acc parallel loop
      do iNodeL = 1,numNodesRankPar
         if (bouCodesNodesPar(iNodeL) .lt. max_num_bou_codes) then
            bcode = bouCodesNodesPar(iNodeL)
            if (bcode == bc_type_unsteady_inlet) then
         
               u_buffer(iNodeL,1) = 0.0_rp
               u_buffer(iNodeL,2) = 0.0_rp
               u_buffer(iNodeL,3) = 0.0_rp 

            end if
         end if 
      end do  
      !$acc end parallel loop

   end subroutine BluffBodySolverIncompAFC_pedri_beforeTimeIteration

   subroutine BluffBodySolverIncompAFC_pedri_afterTimeIteration(this)
      class(BluffBodySolverIncompAFC_pedri), intent(inout) :: this

      if (mpi_rank .eq. 0) close(444)

   end subroutine BluffBodySolverIncompAFC_pedri_afterTimeIteration

   subroutine BluffBodySolverIncompAFC_pedri_afterDt(this,istep)
      class(BluffBodySolverIncompAFC_pedri), intent(inout) :: this
      integer(4), intent(in) :: istep

      integer(4) :: iNodeL, invert
      real(rp)   :: zPoint
      real(rp) :: action_classic

      real(rp) :: ramp_offset, elapsed
   

      !  Start actuating when t > timeBeginActuation
      if (this%time .gt. this%timeBeginActuation) then

         ! Ramp from 0 to "amplitudeActuation_DC" over time "timeActuation_DC" (So that the steady component is not directly applied, possibly causing a crash in the sim)
         elapsed = this%time - this%timeBeginActuation

         if (elapsed < this%timeActuation_DC) then
            ramp_offset = this%amplitudeActuation_DC * elapsed / this%timeActuation_DC
         else
            ramp_offset = this%amplitudeActuation_DC
         end if

         ! Apply CLASSIC ACTUATION 
         action_classic = this%amplitudeActuation*sin(2.0_rp*v_pi*this%frequencyActuation*(this%time - this%timeBeginActuation)) + ramp_offset

         if(this%save_logFile_next==istep) then
            !if (mpi_rank .eq. 0) write(444,'(*(ES16.6,:,","))') this%time, action_classic
            if (mpi_rank .eq. 0) then
               write(444,"(I8,1X,A)", ADVANCE="NO") istep, ","
               write(444,50) this%time, ",", action_classic, ""
               50 format(16(1X,F16.8,1X,A))
            end if
            call flush(444)
         end if

         !$acc parallel loop
         do iNodeL = 1,numNodesRankPar
            if (actionMask(iNodeL) .gt. 0) then

               ! Apply mass conservation strategy: Consecutive actuators are paired so that the opposite mass flow rate is forced (when the flag is activated)
               ! EVEN NUMBER OF ACTUATORS REQUIRED !
               if (MOD(actionMask(iNodeL),2) .eq. 0 .and. this%flag_MassConservationStrategy .eq. 1) then
                  invert = -1
               else 
                  invert = 1
               end if

               u_buffer(iNodeL,1) = action_classic*sin(this%alphaActuation*v_pi/180_rp) * invert
               u_buffer(iNodeL,2) = action_classic*cos(this%alphaActuation*v_pi/180_rp) * invert
               u_buffer(iNodeL,3) = 0.0_rp * invert
               
            end if
         end do
         !$acc end parallel loop

      end if

   end subroutine BluffBodySolverIncompAFC_pedri_afterDt

   subroutine BluffBodySolverIncompAFC_pedri_fill_BC_Types(this)
      class(BluffBodySolverIncompAFC_pedri), intent(inout) :: this

      call this%readJSONBCTypes()

   end subroutine BluffBodySolverIncompAFC_pedri_fill_BC_Types

   subroutine Parse_Real_Vector(str, vec, n)
      implicit none

      character(len=*), intent(in) :: str
      real(rp), intent(out) :: vec(:)
      integer, intent(in) :: n

      integer :: i, start_pos, end_pos
      character(len=256) :: value_str

      start_pos = 1

      do i = 1, n

         end_pos = index(str(start_pos:), ',')

         if (end_pos == 0) then
               value_str = str(start_pos:)
         else
               end_pos = start_pos + end_pos - 2
               value_str = str(start_pos:end_pos)
         end if

         read(value_str, *) vec(i)

         if (index(str(start_pos:), ',') == 0) exit

         start_pos = end_pos + 2

      end do

   end subroutine Parse_Real_Vector

   subroutine BluffBodySolverIncompAFC_pedri_initializeParameters(this)
      use json_module
      implicit none
      class(BluffBodySolverIncompAFC_pedri), intent(inout) :: this
      real(rp) :: mul, mur
      logical :: found, found_aux = .false.
      type(json_file) :: json
      character(len=:) , allocatable :: value

      integer :: num_args, equal_pos, iarg, ierr
      character(len=64) :: arg
      character(len=512) :: N_control_parameters_str="", control_parameters_str=""
      real(rp), allocatable :: control_parameters(:)
      integer :: N_control_parameters
      logical :: output_dir_exists

      ! ------------------ Manage command line ---------------
      ! Get command line args, i.e.: mpirun -n 4 sod2d --N_control_parameters=3 --control_parameters=0.5,0.1,0.8
      num_args = command_argument_count()
      do iarg = 2, num_args                        ! ARGUMENT 1 IS THE JSON FILE
         call get_command_argument(iarg, arg)
         equal_pos = scan(adjustl(trim(arg)), "=")
         if (adjustl(trim(arg(:equal_pos-1))) .eq. "--N_control_parameters") then      ! Number of control parameters to be optimized
            N_control_parameters_str = trim(adjustl(arg(equal_pos+1:)))
         else if (adjustl(trim(arg(:equal_pos-1))) .eq. "--control_parameters") then   ! Control parameters to be optimized (List of parameters separated by ",")
            control_parameters_str = trim(adjustl(arg(equal_pos+1:)))
         else
            stop "Unknown command line argument"
         end if
      end do

      write(this%tag, *) app_color
      
      ! Obtain integer indicating number of control parameters
      read(N_control_parameters_str,*,iostat=ierr) N_control_parameters

      ! Obtain real list of control parameters and assign to physical actuation parameters
      allocate(control_parameters(N_control_parameters))
      call Parse_Real_Vector(control_parameters_str, control_parameters, N_control_parameters)

      this%amplitudeActuation_DC = control_parameters(1)
      this%amplitudeActuation = control_parameters(2)
      this%frequencyActuation = control_parameters(3)

      ! Print received parameters
      if (mpi_rank .eq. 0) then
         write(*,*) "Simulation params:"
         write(*,*) "--tag: ", adjustl(trim(this%tag))
         write(*,*) "--control_parameters: ", control_parameters
      end if

      deallocate(control_parameters)


      call json%initialize()
      call json%load_file(json_filename)


      ! --------------- Set I/O paths ---------------
      call json%get("mesh_h5_file_path",value, found,""); call this%checkFound(found,found_aux)
      write(this%mesh_h5_file_path,*) value
      call json%get("mesh_h5_file_name",value, found,"cylin"); call this%checkFound(found,found_aux)
      write(this%mesh_h5_file_name,*) value

      call json%get("results_path",value, found,""); call this%checkFound(found,found_aux)
      this%output_dir = trim(adjustl(value))//"output_"//trim(adjustl(this%tag))//"/"

      write(this%results_h5_file_path,*) this%output_dir ! path to save h5
      write(this%io_prepend_path,*) this%output_dir      ! path to save surface and log files

      inquire(file=trim(adjustl(this%output_dir)), exist=output_dir_exists)
      if (mpi_rank .eq. 0) then
         if (.not. output_dir_exists) call system("mkdir -p "//trim(adjustl(this%output_dir)))             ! Create results directory
         if (this%restartFile_to_load .gt. 0) call system("cp restart/* "//trim(adjustl(this%output_dir))) ! Copy baseline restarts to start from those
      end if

      call json%get("results_h5_file_name",value, found,"results"); call this%checkFound(found,found_aux)
      !write(this%results_h5_file_name,*) value//"_"//trim(adjustl(this%tag))
      write(this%results_h5_file_name,*) value


      !  --------------  I/O params -------------
      call json%get("final_istep",this%final_istep, found,10000001); call this%checkFound(found,found_aux)
      call json%get("maxPhysTime",this%maxPhysTime, found,20.0_rp); call this%checkFound(found,found_aux)

      call json%get("save_logFile_first",this%save_logFile_first, found, 1); call this%checkFound(found,found_aux)
      call json%get("save_logFile_step",this%save_logFile_step, found, 10); call this%checkFound(found,found_aux)

      call json%get("save_resultsFile_first",this%save_resultsFile_first, found,1); call this%checkFound(found,found_aux)
      call json%get("save_resultsFile_step" ,this%save_resultsFile_step, found,10000); call this%checkFound(found,found_aux)

      call json%get("save_restartFile_first",this%save_restartFile_first, found,1); call this%checkFound(found,found_aux)
      call json%get("save_restartFile_step" ,this%save_restartFile_step, found,10000); call this%checkFound(found,found_aux)


      call json%get("loadRestartFile" ,this%loadRestartFile, found, .false.); call this%checkFound(found,found_aux)
      call json%get("restartFile_to_load" ,this%restartFile_to_load, found,1); call this%checkFound(found,found_aux)

      call json%get("continue_oldLogs" ,this%continue_oldLogs, found, .false.); call this%checkFound(found,found_aux)

      call json%get("saveAvgFile" ,this%saveAvgFile, found, .true.); call this%checkFound(found,found_aux)
      call json%get("loadAvgFile" ,this%loadAvgFile, found, .false.); call this%checkFound(found,found_aux)
      call json%get("initial_avgTime" ,this%initial_avgTime, found, 0.0_rp); call this%checkFound(found,found_aux)

      call json%get("saveSurfaceResults",this%saveSurfaceResults, found,.false.); call this%checkFound(found,found_aux)


      !---------------- Numerical params -------------------
      call json%get("flag_fsp_jacobian",flag_fsp_jacobian, found,.true.); call this%checkFound(found,found_aux)
      call json%get("maxIter",maxIter, found,20); call this%checkFound(found,found_aux)
      call json%get("tol",tol, found,0.001d0); call this%checkFound(found,found_aux)
      call json%get("stau",stau, found,0.022_rp); call this%checkFound(found,found_aux)
      call json%get("T_ilsa",T_ilsa, found,1.0_rp); call this%checkFound(found,found_aux)

      call json%get("cfl_conv",this%cfl_conv, found,0.95_rp); call this%checkFound(found,found_aux)

      call json%get("v0",this%vo, found,1.0_rp); call this%checkFound(found,found_aux)
      call json%get("delta",this%delta, found,1.0_rp); call this%checkFound(found,found_aux)
      call json%get("rho0",this%rho0, found,1.0_rp); call this%checkFound(found,found_aux)
      call json%get("Re",this%Re, found,10000.0_rp); call this%checkFound(found,found_aux)
      call json%get("aoa",this%aoa, found,0.0_rp); call this%checkFound(found,found_aux)

      call json%get("c_sgs",c_sgs, found,0.025_rp); 

      call json%get("flag_lps_stab",flag_lps_stab, found,.false.); call this%checkFound(found,found_aux)
      call json%get("use_high_pass_filter_stab",use_high_pass_filter_stab, found,.true.); call this%checkFound(found,found_aux)

      call json%get("use_constant_dt",flag_use_constant_dt, found,0); call this%checkFound(found,found_aux)
      if(flag_use_constant_dt == 1) then
         call json%get("dt",this%dt, found,0.001_rp); call this%checkFound(found,found_aux)
      end if

      call json%get("period_walave",period_walave, found,1.0_rp); call this%checkFound(found,found_aux)
      call json%get("wmles_walex",wmles_walex, found,0.1_rp); !optional depending of the model
      call json%get("wmles_ny",wmles_ny, found,15); !optional depending of the model

      ! fixed by the type of base class parameters
      incomp_viscosity = (this%rho0*this%delta*this%vo)/this%Re
      flag_mu_factor = 1.0_rp

      nscbc_u_inf = this%vo
      nscbc_p_inf = 0.0_rp
      nscbc_rho_inf = this%rho0

      ! Actuation Parameters
      call json%get("fileControlName",value, found,"rectangleControl.txt"); call this%checkFound(found,found_aux)                         ! Name of the file defining the jet surface limits
      write(this%fileControlName,*) value
      call json%get("alphaActuation",this%alphaActuation, found,0.0_rp); call this%checkFound(found,found_aux)                            ! Jet angle with respect the y-axis
      call json%get("timeBeginActuation",this%timeBeginActuation, found,0.0_rp); call this%checkFound(found,found_aux)                    ! Time when actuation is started
      call json%get("timeActuation_DC",this%timeActuation_DC, found,0.0_rp); call this%checkFound(found,found_aux)                        ! Transient time where the steady component (DC) is progressively being applied
      call json%get("flag_MassConservationStrategy",this%flag_MassConservationStrategy, found,0); call this%checkFound(found,found_aux)   ! Apply mass conservation strategy

      !Witness points parameters
      call json%get("have_witness",this%have_witness, found,.false.)
      if(this%have_witness .eqv. .true.) then
         call json%get("witness_inp_file_name",value, found,"witness.txt"); call this%checkFound(found,found_aux)
         write(this%witness_inp_file_name,*) value
         call json%get("witness_h5_file_name",value, found,"resultwit.h5"); call this%checkFound(found,found_aux)
         write(this%witness_h5_file_name,*) value

         call json%get("leapwit",this%leapwit, found,1); call this%checkFound(found,found_aux)
         call json%get("nwit",this%nwit, found,17986); call this%checkFound(found,found_aux)
         call json%get("wit_save_u_i",this%wit_save_u_i, found,.true.); call this%checkFound(found,found_aux)
         call json%get("wit_save_pr",this%wit_save_pr, found,.true.); call this%checkFound(found,found_aux)
         call json%get("wit_save_rho",this%wit_save_rho, found,.true.); call this%checkFound(found,found_aux)
         call json%get("continue_witness",this%continue_witness, found,.false.); call this%checkFound(found,found_aux)
      end if  

      call this%readJSONLESModelTypes()
      call this%readJSONBuffer()

      call json%destroy()

   end subroutine BluffBodySolverIncompAFC_pedri_initializeParameters

   subroutine BluffBodySolverIncompAFC_pedri_evalInitialConditions(this)
      class(BluffBodySolverIncompAFC_pedri), intent(inout) :: this
      integer(rp) :: matGidSrlOrdered(numNodesRankPar,2)
      integer(4) :: iNodeL
      logical :: readFiles

      !$acc parallel loop
      do iNodeL = 1,numNodesRankPar
         u(iNodeL,1,2) = this%vo*cos(this%aoa*v_pi/180.0_rp)
         u(iNodeL,2,2) = this%vo*sin(this%aoa*v_pi/180.0_rp)
         u(iNodeL,3,2) = 0.0_rp
      end do
      !$acc end parallel loop

      !$acc parallel loop
      do iNodeL = 1,numNodesRankPar
         rho(iNodeL,2) = this%rho0

         eta(iNodeL,2) =0.5_rp*dot_product(u(iNodeL,1:ndime,2),u(iNodeL,1:ndime,2))
         q(iNodeL,1:ndime,2) = rho(iNodeL,2)*u(iNodeL,1:ndime,2)

         q(iNodeL,1:ndime,3) = q(iNodeL,1:ndime,2)
         u(iNodeL,1:ndime,3) = u(iNodeL,1:ndime,2)
         rho(iNodeL,3) = rho(iNodeL,2)
         eta(iNodeL,3) =  eta(iNodeL,2)
         pr(iNodeL,3) =  pr(iNodeL,2)  

         q(iNodeL,1:ndime,4) = q(iNodeL,1:ndime,2)
         u(iNodeL,1:ndime,4) = u(iNodeL,1:ndime,2)
         rho(iNodeL,4) = rho(iNodeL,2)
         eta(iNodeL,4) =  eta(iNodeL,2)
         pr(iNodeL,4) =  pr(iNodeL,2)  
      end do
      !$acc end parallel loop

      !$acc kernels
      mu_e(:,:) = 0.0_rp 
      mu_sgs(:,:) = 0.0_rp
      !$acc end kernels

   end subroutine BluffBodySolverIncompAFC_pedri_evalInitialConditions


   subroutine BluffBodySolverIncompAFC_pedri_initialBuffer(this)
      class(BluffBodySolverIncompAFC_pedri), intent(inout) :: this
      integer(4) :: iNodeL

      !$acc parallel loop
      do iNodeL = 1,numNodesRankPar
            u_buffer(iNodeL,1) = this%vo*cos(this%aoa*v_pi/180.0_rp)
            u_buffer(iNodeL,2) = this%vo*sin(this%aoa*v_pi/180.0_rp)
            u_buffer(iNodeL,3) = 0.0_rp  
      end do
      !$acc end parallel loop

   end subroutine BluffBodySolverIncompAFC_pedri_initialBuffer

end module BluffBodySolverIncompAFC_pedri_mod
