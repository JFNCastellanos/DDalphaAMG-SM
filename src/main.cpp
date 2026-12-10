#include <time.h> 
#include <ctime>
#include "conjugate_gradient.h"
#include "sap.h"
#include "params.h"
#include "methods.h"
#include "io.h"
#include "tests.h"

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi::size);
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi::rank);
        
    //srand(mpi::rank*time(0));
    std::string confFile;
    std::string rhsFile;
    std::string pFile;
    
    
    double m0; //bare mass
    
    //To call the sequential program one has to choose ranks_x = ranks_t = 1
    if (mpi::rank == 0){
         //---Input data---//
        std::cout << " -----------------------------" << std::endl;
        std::cout << "| DDalpha-AMG Schwinger Model |" << std::endl;
        std::cout << " -----------------------------" << std::endl;
        std::cout << "Nx " << LV::Nx << " Nt " << LV::Nt << std::endl;
        std::cout << "ranks_x: ";
        std::cin >> mpi::ranks_x;
        std::cout << "ranks_t: ";
        std::cin >> mpi::ranks_t;
        std::cout << "Levels: ";
        std::cin >> LevelV::levels;
        std::cout << "m0: ";
        std::cin >> m0;
        std::cout << "Twisted mass: ";
        std::cin >> mass::tm;
        std::cout << "Csw constant: ";
        std::cin >> clover::csw;
        std::cout << "Configuration file path: ";
        std::cin >> confFile;
        std::cout << "RHS file path: ";
        std::cin >> rhsFile;
        std::cout << "Method parameters file path: ";
        std::cin >> pFile;
    }

    MPI_Bcast(&mpi::ranks_x, 1, MPI_INT,  0, MPI_COMM_WORLD);
    MPI_Bcast(&mpi::ranks_t, 1, MPI_INT,  0, MPI_COMM_WORLD);
    MPI_Bcast(&LevelV::levels, 1, MPI_INT,  0, MPI_COMM_WORLD);
    MPI_Bcast(&m0, 1, MPI_DOUBLE,  0, MPI_COMM_WORLD);
    MPI_Bcast(&mass::tm, 1, MPI_DOUBLE,  0, MPI_COMM_WORLD);
    MPI_Bcast(&clover::csw, 1, MPI_DOUBLE,  0, MPI_COMM_WORLD);
    broadcast_file_name(confFile);
    broadcast_file_name(rhsFile);
    broadcast_file_name(pFile);
    mass::m0 = m0;

    
    //The order in which these functions are called is very important
    LevelV::maxLevel = LevelV::levels-1;
    allocate_lattice_arrays(); 
    initializeMPI(); //2D rank topology
    readParameters(pFile);
    boundaries();
    
    //--------------------------------------//

    srand((mpi::rank2d+1));
    spinor U(mpi::maxSizeH);
    spinor rhs(mpi::maxSizeH);
    spinor x0(mpi::maxSizeH);   //Zero vector as initial solution

    read_binary(confFile,U);
    clover::Compute_Q(U); //compute clover term
    //read_binary(rhsFile,rhs);
    /*Uncomment for trying with a random right hand side or a point source in case a rhs file is not provided*/
    /*Usually point sources are more challenging for the solvers*/
    //random_rhs(rhs);
    point_source(rhs);
    
    double tol = 1e-10; //tolerance for all the methods
    Methods methods(U,rhs,x0,m0,tol);
    printParameters();
#ifdef EXPORT_LINKS_ONLY
    //Built with -DEXPORT_LINKS_ONLY: only the AMG set-up runs and the coarse links are written
    //(used by python_analysis/run_ensemble_links.sh). Normal builds skip this block.
    methods.ExportCoarseLinks();
    free_lattice_arrays();
    MPI_Finalize();
    return 0;
#endif
    //Comment any method if you don't want to test it against DDalpha. Bear in mind that for very ill conditioned systems
    //and large lattices they might take a long time.
    
    //methods.BiCG(10000,true);
    methods.CG(true);
    int m = 100, restarts = 1000; 
    methods.GMRES(m,restarts,true);
    int xblocks = 4, tblocks = 4; //For stand-alone SAP 
    //methods.SAP(100,xblocks,tblocks,true);
    //methods.FGMRES_sap(m,restarts,true); //FGMRES with SAP preconditioner
    //methods.Vcycle(100,true); //V-Cycle stand alone solver
    //methods.Kcycle(100,true); //K-cycle stand alone solver
    //methods.StoreMatrices(); //Uncomment to store fine-grid D operator and coarsest-grid D operator
    methods.FGMRES_amg_vcycle(AMGV::nu1,AMGV::nu2,true); //V-cycle preconditioner with FGMRES solver
    methods.FGMRES_amg_kcycle(AMGV::nu1,AMGV::nu2,true); //K-cycle preconditioenr with FGMRES solver
    if (mpi::rank2d == 0)
        std::cout << "Checking solution of V-cycle" << std::endl;
    methods.check_solution(methods.xFGMRES_AMG_vcycle);
    
    if (mpi::rank2d == 0)
        std::cout << "Checking solution of K-cycle" << std::endl;
    methods.check_solution(methods.xFGMRES_AMG_kcycle);

    

     //Free coordinate arrays
    free_lattice_arrays();
    MPI_Finalize();

	return 0;
}
